"""Video reading, quality checks, camera stability estimation, and H.264 export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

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


def load_video_frames(
    video_path: str | Path,
    rotation_deg: int = 0,
    max_dim: Optional[int] = 1080,
    max_frames: int = 1200,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[List[np.ndarray], VideoMetadata]:
    """Load RGB video frames with optional rotation and downscaling.

    Returns RGB frames (uint8, HxWx3) and video metadata.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el vídeo: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1.0 or np.isnan(fps):
        fps = 30.0
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames_rgb: List[np.ndarray] = []
    idx = 0
    while idx < max_frames:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break
        if rotation_deg in (90, 180, 270):
            frame_bgr = _rotate_frame(frame_bgr, rotation_deg)
        frame_bgr = _resize_if_needed(frame_bgr, max_dim)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames_rgb.append(frame_rgb)
        idx += 1
        if progress_cb and reported_frames > 0 and idx % 10 == 0:
            progress_cb(min(1.0, idx / float(min(reported_frames, max_frames))))

    cap.release()

    if not frames_rgb:
        raise ValueError("El archivo de vídeo no contiene fotogramas legibles.")

    h, w = frames_rgb[0].shape[:2]
    frame_count = len(frames_rgb)
    duration_s = frame_count / fps

    metadata = VideoMetadata(
        width=w,
        height=h,
        fps=fps,
        frame_count=frame_count,
        duration_s=duration_s,
        original_width=orig_w or w,
        original_height=orig_h or h,
    )
    if progress_cb:
        progress_cb(1.0)
    return frames_rgb, metadata


def estimate_camera_stability(frames_rgb: List[np.ndarray]) -> float:
    """Estimate background stability (0.0 = unstable/panning, 1.0 = tripod fixed).

    Samples border regions across up to 30 frame pairs using phase correlation so
    player motion in the center does not penalize a fixed camera.
    """
    n = len(frames_rgb)
    if n < 3:
        return 1.0

    step = max(1, n // 25)
    indices = list(range(0, n - step, step))
    shifts: List[float] = []

    for i in indices:
        g1 = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(frames_rgb[i + step], cv2.COLOR_RGB2GRAY)

        # Downscale for speed and mask center where the player stands
        h, w = g1.shape
        target_w = 320
        scale = target_w / float(max(w, 1))
        small_size = (target_w, max(64, int(round(h * scale))))
        s1 = cv2.resize(g1, small_size).astype(np.float32)
        s2 = cv2.resize(g2, small_size).astype(np.float32)

        sh, sw = s1.shape
        # Mask central 45% width so player motion affects correlation less
        x0, x1 = int(sw * 0.275), int(sw * 0.725)
        s1[:, x0:x1] = 0.0
        s2[:, x0:x1] = 0.0

        (dx, dy), response = cv2.phaseCorrelate(s1, s2)
        if response > 0.15:
            shift_px = float(np.hypot(dx, dy))
            shifts.append(shift_px)

    if not shifts:
        return 0.85

    median_shift = float(np.median(shifts))
    # < 0.8 px per step on 320px width is rock solid; > 6 px is heavy panning
    score = float(np.clip(1.0 - max(0.0, median_shift - 0.6) / 5.5, 0.0, 1.0))
    return score


def evaluate_video_quality(
    frames_rgb: List[np.ndarray], metadata: VideoMetadata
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

    stability = estimate_camera_stability(frames_rgb)
    if stability >= 0.80:
        stab_status = "stable"
        stab_msg = f"Cámara estable ({stability * 100:.0f}%)."
    elif stability >= 0.55:
        stab_status = "moderate"
        stab_msg = f"Ligero movimiento de cámara ({stability * 100:.0f}%)."
        warnings.append(
            "Se detecta ligero movimiento de cámara. Usar trípode mejora la medida de salto."
        )
    else:
        stab_status = "unstable"
        stab_msg = f"Cámara en movimiento ({stability * 100:.0f}%)."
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
        camera_stability_score=stability,
        camera_stability_status=stab_status,
        camera_stability_message=stab_msg,
        warnings=warnings,
    )


def export_video_h264(
    frames_rgb: List[np.ndarray],
    output_path: str | Path,
    fps: float,
) -> Path:
    """Export RGB frames as browser-compatible H.264 MP4 (fallback to OpenCV mp4v)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Ensure even dimensions required by yuv420p / libx264
    h, w = frames_rgb[0].shape[:2]
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    needs_crop = (even_w != w) or (even_h != h)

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
            for frame in frames_rgb:
                if needs_crop:
                    frame = frame[:even_h, :even_w]
                writer.append_data(frame)
        finally:
            writer.close()
        return out
    except Exception:
        # Fallback to OpenCV mp4v if ffmpeg/imageio fails
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out), fourcc, float(fps), (even_w, even_h))
        try:
            for frame in frames_rgb:
                if needs_crop:
                    frame = frame[:even_h, :even_w]
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return out
