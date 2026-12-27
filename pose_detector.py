"""MediaPipe Pose Landmarker (Tasks API) wrapper and skeleton overlay renderer."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np


# MediaPipe 33-point Pose landmark indices
LM = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

SKELETON_CONNECTIONS: Sequence[Tuple[int, int]] = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
)

MODEL_URLS = {
    "heavy": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
    ),
    "full": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "lite": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
}


@dataclass
class PoseFrame:
    frame_idx: int
    timestamp_ms: int
    detected: bool
    landmarks_px: np.ndarray  # shape (33, 2) in real pixel coordinates (x, y)
    landmarks_world: np.ndarray  # shape (33, 3) in meters (hip-centered 3D)
    visibility: np.ndarray  # shape (33,) in [0, 1]


def ensure_pose_model(
    variant: str = "full", models_dir: str | Path = "models"
) -> Path:
    """Download the requested MediaPipe PoseLandmarker .task model if missing."""
    if variant not in MODEL_URLS:
        raise ValueError(f"Variante de modelo no soportada: {variant}")

    folder = Path(models_dir)
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / f"pose_landmarker_{variant}.task"

    if not model_path.exists() or model_path.stat().st_size < 100_000:
        url = MODEL_URLS[variant]
        tmp_path = model_path.with_suffix(".task.tmp")
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(model_path)

    return model_path


class ServePoseDetector:
    """Runs MediaPipe PoseLandmarker in VIDEO mode across a stream of RGB frames."""

    def __init__(
        self,
        model_variant: str = "full",
        models_dir: str | Path = "models",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = ensure_pose_model(model_variant, models_dir)
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

    def process_frame_stream(
        self,
        frame_stream: Iterable[Tuple[int, np.ndarray]],
        fps: float,
        estimated_total: int = 0,
        on_frame: Optional[Callable[[int, np.ndarray], None]] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
    ) -> Tuple[List[PoseFrame], int, int]:
        """Extract 2D pixel and 3D world pose landmarks in a single low-RAM pass.

        Returns (pose_frames, width, height).
        """
        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        results: List[PoseFrame] = []
        last_ts = -1
        out_w, out_h = 0, 0

        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            for idx, frame in frame_stream:
                h, w = frame.shape[:2]
                out_w, out_h = w, h

                if on_frame is not None:
                    on_frame(idx, frame)

                ts_ms = int(round((idx * 1000.0) / fps))
                if ts_ms <= last_ts:
                    ts_ms = last_ts + 1
                last_ts = ts_ms

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                detection = landmarker.detect_for_video(mp_image, ts_ms)

                if detection.pose_landmarks and len(detection.pose_landmarks) > 0:
                    lms_2d = detection.pose_landmarks[0]
                    pts_px = np.array(
                        [[lm.x * w, lm.y * h] for lm in lms_2d], dtype=np.float64
                    )
                    vis = np.array(
                        [
                            float(lm.visibility)
                            if lm.visibility is not None
                            else 1.0
                            for lm in lms_2d
                        ],
                        dtype=np.float64,
                    )

                    if (
                        detection.pose_world_landmarks
                        and len(detection.pose_world_landmarks) > 0
                    ):
                        lms_3d = detection.pose_world_landmarks[0]
                        pts_world = np.array(
                            [[lm.x, lm.y, lm.z] for lm in lms_3d], dtype=np.float64
                        )
                    else:
                        pts_world = np.full((33, 3), np.nan, dtype=np.float64)

                    results.append(
                        PoseFrame(
                            frame_idx=idx,
                            timestamp_ms=ts_ms,
                            detected=True,
                            landmarks_px=pts_px,
                            landmarks_world=pts_world,
                            visibility=vis,
                        )
                    )
                else:
                    results.append(
                        PoseFrame(
                            frame_idx=idx,
                            timestamp_ms=ts_ms,
                            detected=False,
                            landmarks_px=np.full((33, 2), np.nan, dtype=np.float64),
                            landmarks_world=np.full((33, 3), np.nan, dtype=np.float64),
                            visibility=np.zeros((33,), dtype=np.float64),
                        )
                    )

                if progress_cb and estimated_total > 0 and idx % 5 == 0:
                    progress_cb(min(1.0, (idx + 1) / float(estimated_total)))

        if progress_cb:
            progress_cb(1.0)
        return results, out_w, out_h


def draw_pose_overlay(
    frame_rgb: np.ndarray,
    landmarks_px: np.ndarray,
    visibility: np.ndarray,
    metrics_hud: Dict[str, Optional[float]],
    wrist_trail: Optional[List[Tuple[int, int]]] = None,
    phase_label: Optional[str] = None,
    dominant_side: str = "right",
    min_vis: float = 0.45,
) -> np.ndarray:
    """Render skeleton, wrist trajectory trail, live angle HUD, and phase banner."""
    canvas = frame_rgb.copy()
    h, w = canvas.shape[:2]
    scale = max(0.55, min(w, h) / 720.0)
    thickness = max(2, int(round(2.5 * scale)))

    # 1. Wrist trail (dominant hand trajectory)
    if wrist_trail and len(wrist_trail) >= 2:
        n_trail = len(wrist_trail)
        for i in range(1, n_trail):
            alpha = i / float(n_trail)
            color = (int(255 * alpha), int(210 * alpha), 40)
            cv2.line(
                canvas,
                wrist_trail[i - 1],
                wrist_trail[i],
                color,
                max(2, int(round(3 * scale * alpha))),
                cv2.LINE_AA,
            )

    # 2. Skeleton edges
    dom_arm_edges = {(12, 14), (14, 16)} if dominant_side == "right" else {(11, 13), (13, 15)}
    for i, j in SKELETON_CONNECTIONS:
        if (
            visibility[i] >= min_vis
            and visibility[j] >= min_vis
            and not np.isnan(landmarks_px[i]).any()
            and not np.isnan(landmarks_px[j]).any()
        ):
            p1 = (int(round(landmarks_px[i, 0])), int(round(landmarks_px[i, 1])))
            p2 = (int(round(landmarks_px[j, 0])), int(round(landmarks_px[j, 1])))
            color = (255, 140, 0) if (i, j) in dom_arm_edges else (46, 213, 115)
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)

    # 3. Key joints
    joint_ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    radius = max(3, int(round(4.5 * scale)))
    for idx in joint_ids:
        if visibility[idx] >= min_vis and not np.isnan(landmarks_px[idx]).any():
            pt = (int(round(landmarks_px[idx, 0])), int(round(landmarks_px[idx, 1])))
            cv2.circle(canvas, pt, radius, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, radius, (20, 20, 20), 1, cv2.LINE_AA)

    # 4. Semi-transparent HUD panel (top-left)
    hud_lines = []
    if metrics_hud.get("knee_angle") is not None:
        hud_lines.append(f"Rodilla min: {metrics_hud['knee_angle']:.0f} deg")
    if metrics_hud.get("elbow_angle") is not None:
        hud_lines.append(f"Codo ejecutor: {metrics_hud['elbow_angle']:.0f} deg")
    if metrics_hud.get("shoulder_tilt") is not None:
        hud_lines.append(f"Inclin. hombros: {metrics_hud['shoulder_tilt']:+.0f} deg")
    if metrics_hud.get("arm_trunk_angle") is not None:
        hud_lines.append(f"Brazo-tronco: {metrics_hud['arm_trunk_angle']:.0f} deg")

    if hud_lines:
        pad = int(round(12 * scale))
        line_h = int(round(26 * scale))
        box_w = int(round(275 * scale))
        box_h = pad * 2 + line_h * len(hud_lines)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (pad, pad), (pad + box_w, pad + box_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

        font_scale = 0.62 * scale
        for idx, text in enumerate(hud_lines):
            y = pad + int(round(22 * scale)) + idx * line_h
            cv2.putText(
                canvas,
                text,
                (pad + int(round(10 * scale)), y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (248, 250, 252),
                max(1, int(round(1.6 * scale))),
                cv2.LINE_AA,
            )

    # 5. Phase badge (top-right)
    if phase_label:
        font_scale = 0.72 * scale
        (tw, th), _ = cv2.getTextSize(
            phase_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(2, int(round(2 * scale)))
        )
        pad = int(round(12 * scale))
        x1 = max(pad, w - tw - pad * 3)
        y1 = pad
        x2 = w - pad
        y2 = pad + th + pad * 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (234, 88, 12), -1)
        cv2.putText(
            canvas,
            phase_label,
            (x1 + pad, y2 - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(2, int(round(2 * scale))),
            cv2.LINE_AA,
        )

    return canvas
