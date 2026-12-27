"""Streaming video I/O, quality checks, camera stability estimation, and H.264 export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    original_width: int
    original_height: int


@dataclass
class VideoQualityReport:
    fps: float
    fps_status: str  # "optimal" | "acceptable" | "low"
    fps_message: str
    resolution_status: str  # "optimal" | "acceptable" | "low"
    resolution_message: str
    camera_stability_score: float  # 0.0 (shaky/panning) to 1.0 (tripod-steady)
    camera_stability_status: str  # "stable" | "moderate" | "unstable"
    camera_stability_message: str
    warnings: List[str]


def _rotate_frame(frame: np.ndarray, rotation_deg: int) -> np.ndarray:
    if rotation_deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation_deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation_deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _resize_if_needed(frame: np.ndarray, max_dim: Optional[int]) -> np.ndarray:
    if not max_dim or max_dim <= 0:
        return frame
    h, w = frame.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return frame
    scale = max_dim / float(largest)
    new_w = max(2, int(round(w * scale)) // 2 * 2)
    new_h = max(2, int(round(h * scale)) // 2 * 2)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _prepare_rgb_frame(
    frame_bgr: np.ndarray, rotation_deg: int, max_dim: Optional[int]
) -> np.ndarray:
    if rotation_deg in (90, 180, 270):
        frame_bgr = _rotate_frame(frame_bgr, rotation_deg)
    frame_bgr = _resize_if_needed(frame_bgr, max_dim)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def probe_video_info(video_path: str | Path) -> Tuple[float, int, int, int]:
    """Quickly inspect (fps, reported_frame_count, orig_w, orig_h) without decoding all frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el vídeo: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1.0 or np.isnan(fps):
            fps = 30.0
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return fps, reported_frames, orig_w, orig_h
    finally:
        cap.release()


def iter_video_frames(
    video_path: str | Path,
    rotation_deg: int = 0,
    max_dim: Optional[int] = 720,
    max_frames: int = 900,
) -> Iterator[Tuple[int, np.ndarray]]:
    """Stream RGB frames one-by-one from disk to keep memory usage low on cloud/mobile."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el vídeo: {video_path}")

    idx = 0
    try:
        while idx < max_frames:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            yield idx, _prepare_rgb_frame(frame_bgr, rotation_deg, max_dim)
            idx += 1
    finally:
        cap.release()


def read_frame_at(
    video_path: str | Path,
    frame_idx: int,
    rotation_deg: int = 0,
    max_dim: Optional[int] = 720,
) -> Optional[np.ndarray]:
    """Decode a single RGB frame at the given 0-based index."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            # Fallback to sequential scan if container lacks seek index
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            curr = 0
            while curr <= frame_idx:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    return None
                curr += 1
        return _prepare_rgb_frame(frame_bgr, rotation_deg, max_dim)
    finally:
        cap.release()


def make_stability_thumbnail(frame_rgb: np.ndarray) -> np.ndarray:
    """Create a tiny 320px-wide grayscale thumbnail with central player region masked."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    target_w = 320
    scale = target_w / float(max(w, 1))
    small = cv2.resize(
        gray, (target_w, max(64, int(round(h * scale))))
    ).astype(np.float32)
    _, sw = small.shape
    x0, x1 = int(sw * 0.275), int(sw * 0.725)
    small[:, x0:x1] = 0.0
    return small


def estimate_camera_stability_from_thumbnails(
    sample_thumbs: List[np.ndarray],
) -> float:
    """Estimate background stability (0.0 = panning/shaky, 1.0 = fixed tripod)."""
    if len(sample_thumbs) < 2:
        return 1.0

    shifts: List[float] = []
    for i in range(len(sample_thumbs) - 1):
        (dx, dy), response = cv2.phaseCorrelate(sample_thumbs[i], sample_thumbs[i + 1])
        if response > 0.15:
            shifts.append(float(np.hypot(dx, dy)))

    if not shifts:
        return 0.85

    median_shift = float(np.median(shifts))
    return float(np.clip(1.0 - max(0.0, median_shift - 0.6) / 5.5, 0.0, 1.0))


def evaluate_video_quality(
    metadata: VideoMetadata,
    stability_score: float,
) -> VideoQualityReport:
    """Assess recording quality before trusting biomechanical numbers."""
    warnings: List[str] = []

    if metadata.fps >= 90:
        fps_status = "optimal"
        fps_message = f"{metadata.fps:.0f} fps (óptimo para impacto y racket drop)."
    elif metadata.fps >= 50:
        fps_status = "acceptable"
        fps_message = (
            f"{metadata.fps:.0f} fps (aceptable; el impacto puede variar ±1 frame)."
        )
    else:
        fps_status = "low"
        fps_message = (
            f"{metadata.fps:.0f} fps (bajo: el impacto real suele caer entre fotogramas)."
        )
        warnings.append(
            f"FPS bajos ({metadata.fps:.0f} fps). Graba a 60–120 fps para mayor precisión en el impacto."
        )

    short_side = min(metadata.original_width, metadata.original_height)
    if short_side >= 720:
        res_status = "optimal"
        res_message = (
            f"{metadata.original_width}×{metadata.original_height} px (buena nitidez)."
        )
    elif short_side >= 480:
        res_status = "acceptable"
        res_message = (
            f"{metadata.original_width}×{metadata.original_height} px (aceptable)."
        )
    else:
        res_status = "low"
        res_message = (
            f"{metadata.original_width}×{metadata.original_height} px (resolución baja)."
        )
        warnings.append(
            "Resolución reducida: puede bajar la precisión en muñecas y tobillos."
        )

    if stability_score >= 0.80:
        stab_status = "stable"
        stab_msg = f"Cámara estable ({stability_score * 100:.0f}%)."
    elif stability_score >= 0.55:
        stab_status = "moderate"
        stab_msg = f"Ligero movimiento de cámara ({stability_score * 100:.0f}%)."
        warnings.append(
            "Se detecta ligero movimiento de cámara. Usar trípode mejora la medida de salto."
        )
    else:
        stab_status = "unstable"
        stab_msg = f"Cámara en movimiento ({stability_score * 100:.0f}%)."
        warnings.append(
            "La cámara parece moverse durante el saque: las métricas de salto y altura de impacto pueden perder precisión."
        )

    if metadata.duration_s > 12.0:
        warnings.append(
            f"El clip dura {metadata.duration_s:.1f} s. Recortar el vídeo a 2–5 s alrededor de un único saque acelera el análisis y evita confusiones."
        )

    return VideoQualityReport(
        fps=metadata.fps,
        fps_status=fps_status,
        fps_message=fps_message,
        resolution_status=res_status,
        resolution_message=res_message,
        camera_stability_score=stability_score,
        camera_stability_status=stab_status,
        camera_stability_message=stab_msg,
        warnings=warnings,
    )


def export_annotated_video_streaming(
    video_path: str | Path,
    output_path: str | Path,
    fps: float,
    total_frames: int,
    rotation_deg: int,
    max_dim: Optional[int],
    render_frame_fn: Callable[[int, np.ndarray], np.ndarray],
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Path:
    """Stream frames from disk, annotate each frame, and encode H.264 MP4 with low RAM."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    frame_gen = iter_video_frames(
        video_path,
        rotation_deg=rotation_deg,
        max_dim=max_dim,
        max_frames=total_frames,
    )

    try:
        first_idx, first_raw = next(frame_gen)
    except StopIteration as exc:
        raise ValueError("No se encontraron fotogramas para exportar.") from exc

    first_out = render_frame_fn(first_idx, first_raw)
    h, w = first_out.shape[:2]
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    needs_crop = (even_w != w) or (even_h != h)

    def _crop(img: np.ndarray) -> np.ndarray:
        return img[:even_h, :even_w] if needs_crop else img

    try:
        import imageio.v2 as imageio

        writer = imageio.get_writer(
            str(out),
            fps=float(fps),
            codec="libx264",
            quality=7,
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
        try:
            writer.append_data(_crop(first_out))
            for idx, raw in frame_gen:
                writer.append_data(_crop(render_frame_fn(idx, raw)))
                if progress_cb and (idx % 10 == 0 or idx == total_frames - 1):
                    progress_cb((idx + 1) / float(max(total_frames, 1)))
        finally:
            writer.close()
        return out
    except Exception:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out), fourcc, float(fps), (even_w, even_h))
        try:
            writer.write(cv2.cvtColor(_crop(first_out), cv2.COLOR_RGB2BGR))
            for idx, raw in frame_gen:
                annotated = _crop(render_frame_fn(idx, raw))
                writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                if progress_cb and (idx % 10 == 0 or idx == total_frames - 1):
                    progress_cb((idx + 1) / float(max(total_frames, 1)))
        finally:
            writer.release()
        return out
