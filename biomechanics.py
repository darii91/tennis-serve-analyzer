"""Tennis serve biomechanical calculations and anchored phase detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from pose_detector import LM


@dataclass
class ServePhases:
    trophy_idx: int
    racket_drop_idx: int
    impact_idx: int
    trophy_to_drop_ms: float
    drop_to_impact_ms: float
    total_drive_ms: float


@dataclass
class ServeTimeSeries:
    time_s: np.ndarray
    front_knee_deg: np.ndarray
    back_knee_deg: np.ndarray
    min_knee_deg: np.ndarray
    elbow_2d_deg: np.ndarray
    elbow_3d_deg: np.ndarray
    shoulder_tilt_deg: np.ndarray
    arm_trunk_2d_deg: np.ndarray
    arm_trunk_3d_deg: np.ndarray
    wrist_height_norm: np.ndarray
    hip_elevation_norm: np.ndarray
    wrist_rel_shoulder_norm: np.ndarray
    forward_hip_shift_norm: np.ndarray
    player_height_px: float


@dataclass
class ServeSummaryMetrics:
    trophy_min_knee_deg: Optional[float]
    trophy_front_knee_deg: Optional[float]
    trophy_back_knee_deg: Optional[float]
    trophy_shoulder_tilt_deg: Optional[float]
    racket_drop_wrist_depth_norm: Optional[float]
    racket_drop_elbow_deg: Optional[float]
    impact_elbow_2d_deg: Optional[float]
    impact_elbow_3d_deg: Optional[float]
    impact_arm_trunk_2d_deg: Optional[float]
    impact_arm_trunk_3d_deg: Optional[float]
    impact_wrist_height_norm: Optional[float]
    leg_drive_jump_norm: Optional[float]
    forward_jump_norm: Optional[float]
    trophy_to_drop_ms: float
    drop_to_impact_ms: float
    impact_wrist_visibility: float
    trophy_knee_visibility: float


def compute_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute internal angle ABC in degrees for arrays of shape (N, D)."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba, axis=-1)
    norm_bc = np.linalg.norm(bc, axis=-1)
    denom = norm_ba * norm_bc
    valid = (denom > 1e-6) & (~np.isnan(denom))

    angles = np.full((a.shape[0],), np.nan, dtype=np.float64)
    if np.any(valid):
        cos_theta = np.sum(ba[valid] * bc[valid], axis=-1) / denom[valid]
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angles[valid] = np.degrees(np.arccos(cos_theta))
    return angles


def _estimate_standing_height_px(landmarks_px: np.ndarray) -> float:
    """Estimate player's standing height in pixels using early frames (median)."""
    nose_y = landmarks_px[:, LM["nose"], 1]
    l_ankle_y = landmarks_px[:, LM["left_ankle"], 1]
    r_ankle_y = landmarks_px[:, LM["right_ankle"], 1]
    ankle_y = np.fmax(l_ankle_y, r_ankle_y)
    span = ankle_y - nose_y
    valid = span[(~np.isnan(span)) & (span > 40.0)]
    if len(valid) == 0:
        return 400.0
    # Nose-to-ankle is roughly 0.87 of total height
    return float(np.percentile(valid, 75) / 0.87)


def _side_keys(handedness: str) -> Tuple[str, str]:
    """Return (dominant_side, non_dominant_side) prefixes ('right'/'left')."""
    if handedness == "left":
        return "left", "right"
    return "right", "left"


def compute_serve_time_series(
    landmarks_px: np.ndarray,
    landmarks_world: np.ndarray,
    fps: float,
    handedness: str = "right",
) -> ServeTimeSeries:
    """Compute all frame-by-frame biomechanical time series."""
    n = landmarks_px.shape[0]
    time_s = np.arange(n, dtype=np.float64) / float(fps)

    dom, non = _side_keys(handedness)
    # In tennis serves, the front leg is on the non-dominant (toss) side
    front_knee = compute_angle(
        landmarks_px[:, LM[f"{non}_hip"]],
        landmarks_px[:, LM[f"{non}_knee"]],
        landmarks_px[:, LM[f"{non}_ankle"]],
    )
    back_knee = compute_angle(
        landmarks_px[:, LM[f"{dom}_hip"]],
        landmarks_px[:, LM[f"{dom}_knee"]],
        landmarks_px[:, LM[f"{dom}_ankle"]],
    )
    min_knee = np.fmin(front_knee, back_knee)

    elbow_2d = compute_angle(
        landmarks_px[:, LM[f"{dom}_shoulder"]],
        landmarks_px[:, LM[f"{dom}_elbow"]],
        landmarks_px[:, LM[f"{dom}_wrist"]],
    )
    elbow_3d = compute_angle(
        landmarks_world[:, LM[f"{dom}_shoulder"]],
        landmarks_world[:, LM[f"{dom}_elbow"]],
        landmarks_world[:, LM[f"{dom}_wrist"]],
    )

    arm_trunk_2d = compute_angle(
        landmarks_px[:, LM[f"{dom}_hip"]],
        landmarks_px[:, LM[f"{dom}_shoulder"]],
        landmarks_px[:, LM[f"{dom}_elbow"]],
    )
    arm_trunk_3d = compute_angle(
        landmarks_world[:, LM[f"{dom}_hip"]],
        landmarks_world[:, LM[f"{dom}_shoulder"]],
        landmarks_world[:, LM[f"{dom}_elbow"]],
    )

    # Shoulder tilt: positive when toss shoulder (non-dom) is higher than hitting shoulder (dom)
    # Remember: image Y grows downward!
    sh_dom = landmarks_px[:, LM[f"{dom}_shoulder"]]
    sh_non = landmarks_px[:, LM[f"{non}_shoulder"]]
    dx = np.abs(sh_non[:, 0] - sh_dom[:, 0])
    dy_up = sh_dom[:, 1] - sh_non[:, 1]  # positive if non-dominant shoulder is higher
    shoulder_tilt = np.degrees(np.arctan2(dy_up, np.maximum(dx, 1e-3)))
    invalid_sh = np.isnan(sh_dom[:, 0]) | np.isnan(sh_non[:, 0])
    shoulder_tilt[invalid_sh] = np.nan

    player_h = _estimate_standing_height_px(landmarks_px)

    # Baseline ground reference: median ankle Y in the first 20% of the clip
    early_end = max(3, int(n * 0.20))
    ankles_y = np.fmax(
        landmarks_px[:, LM["left_ankle"], 1],
        landmarks_px[:, LM["right_ankle"], 1],
    )
    valid_early_ankles = ankles_y[:early_end][~np.isnan(ankles_y[:early_end])]
    ground_y = (
        float(np.median(valid_early_ankles))
        if len(valid_early_ankles) > 0
        else float(np.nanmedian(ankles_y))
    )

    hip_mid = 0.5 * (
        landmarks_px[:, LM["left_hip"]] + landmarks_px[:, LM["right_hip"]]
    )
    valid_early_hip_y = hip_mid[:early_end, 1][~np.isnan(hip_mid[:early_end, 1])]
    baseline_hip_y = (
        float(np.median(valid_early_hip_y))
        if len(valid_early_hip_y) > 0
        else float(np.nanmedian(hip_mid[:, 1]))
    )
    valid_early_hip_x = hip_mid[:early_end, 0][~np.isnan(hip_mid[:early_end, 0])]
    baseline_hip_x = (
        float(np.median(valid_early_hip_x))
        if len(valid_early_hip_x) > 0
        else float(np.nanmedian(hip_mid[:, 0]))
    )

    dom_wrist_y = landmarks_px[:, LM[f"{dom}_wrist"], 1]
    dom_shoulder_y = landmarks_px[:, LM[f"{dom}_shoulder"], 1]

    wrist_height_norm = (ground_y - dom_wrist_y) / player_h
    hip_elevation_norm = (baseline_hip_y - hip_mid[:, 1]) / player_h
    # Positive when wrist is ABOVE shoulder, negative when wrist drops BELOW shoulder
    wrist_rel_shoulder_norm = (dom_shoulder_y - dom_wrist_y) / player_h
    forward_hip_shift_norm = np.abs(hip_mid[:, 0] - baseline_hip_x) / player_h

    return ServeTimeSeries(
        time_s=time_s,
        front_knee_deg=front_knee,
        back_knee_deg=back_knee,
        min_knee_deg=min_knee,
        elbow_2d_deg=elbow_2d,
        elbow_3d_deg=elbow_3d,
        shoulder_tilt_deg=shoulder_tilt,
        arm_trunk_2d_deg=arm_trunk_2d,
        arm_trunk_3d_deg=arm_trunk_3d,
        wrist_height_norm=wrist_height_norm,
        hip_elevation_norm=hip_elevation_norm,
        wrist_rel_shoulder_norm=wrist_rel_shoulder_norm,
        forward_hip_shift_norm=forward_hip_shift_norm,
        player_height_px=player_h,
    )


def detect_serve_phases(ts: ServeTimeSeries, fps: float) -> ServePhases:
    """Detect Impact first, then search backwards for Trophy and between them for Racket Drop."""
    n = len(ts.time_s)
    if n < 5:
        return ServePhases(0, max(0, n // 2), max(0, n - 1), 0.0, 0.0, 0.0)

    # 1. Impact: peak vertical reach of dominant wrist (prefer extended arm above shoulder)
    score_impact = ts.wrist_height_norm.copy()
    # Small bonus for high elbow extension so we pick contact rather than early trophy lift
    elbow_bonus = np.where(
        ~np.isnan(ts.elbow_2d_deg),
        np.clip((ts.elbow_2d_deg - 110.0) / 70.0, 0.0, 1.0) * 0.12,
        0.0,
    )
    combined_impact = score_impact + elbow_bonus
    if np.all(np.isnan(combined_impact)):
        impact_idx = int(n * 0.65)
    else:
        impact_idx = int(np.nanargmax(combined_impact))

    # 2. Trophy position: search backwards in [impact - 1.35s, impact - 0.16s]
    search_start = max(0, impact_idx - int(round(1.35 * fps)))
    search_end = max(search_start + 1, impact_idx - int(round(0.16 * fps)))
    knee_slice = ts.min_knee_deg[search_start:search_end]
    if len(knee_slice) > 0 and not np.all(np.isnan(knee_slice)):
        trophy_idx = search_start + int(np.nanargmin(knee_slice))
    else:
        trophy_idx = max(0, impact_idx - int(round(0.45 * fps)))

    # 3. Racket drop proxy: lowest wrist relative to shoulder between trophy and impact
    drop_start = min(impact_idx, trophy_idx + max(1, int(round(0.03 * fps))))
    drop_end = max(drop_start + 1, impact_idx - max(1, int(round(0.03 * fps))))
    if drop_start < drop_end:
        wrist_slice = ts.wrist_rel_shoulder_norm[drop_start:drop_end]
        if not np.all(np.isnan(wrist_slice)):
            racket_drop_idx = drop_start + int(np.nanargmin(wrist_slice))
        else:
            racket_drop_idx = (trophy_idx + impact_idx) // 2
    else:
        racket_drop_idx = (trophy_idx + impact_idx) // 2

    return build_phases_from_indices(trophy_idx, racket_drop_idx, impact_idx, fps)


def build_phases_from_indices(
    trophy_idx: int, racket_drop_idx: int, impact_idx: int, fps: float
) -> ServePhases:
    """Create ServePhases with timing intervals from explicit frame indices."""
    t_to_d = ((racket_drop_idx - trophy_idx) / float(fps)) * 1000.0
    d_to_i = ((impact_idx - racket_drop_idx) / float(fps)) * 1000.0
    total = ((impact_idx - trophy_idx) / float(fps)) * 1000.0
    return ServePhases(
        trophy_idx=int(trophy_idx),
        racket_drop_idx=int(racket_drop_idx),
        impact_idx=int(impact_idx),
        trophy_to_drop_ms=t_to_d,
        drop_to_impact_ms=d_to_i,
        total_drive_ms=total,
    )


def _safe_val(arr: np.ndarray, idx: int) -> Optional[float]:
    if idx < 0 or idx >= len(arr):
        return None
    v = float(arr[idx])
    return None if np.isnan(v) else v


def summarize_metrics(
    ts: ServeTimeSeries,
    phases: ServePhases,
    visibility: np.ndarray,
    handedness: str = "right",
) -> ServeSummaryMetrics:
    """Extract scalar summary metrics at the confirmed key phases."""
    dom, non = _side_keys(handedness)
    t_i = phases.trophy_idx
    d_i = phases.racket_drop_idx
    c_i = phases.impact_idx

    # Windowed max jump around impact (±3 frames) to account for slight offset
    lo = max(0, c_i - 3)
    hi = min(len(ts.hip_elevation_norm), c_i + 4)
    jump_slice = ts.hip_elevation_norm[lo:hi]
    leg_drive_jump = (
        None if np.all(np.isnan(jump_slice)) else float(np.nanmax(jump_slice))
    )

    fwd_slice = ts.forward_hip_shift_norm[t_i : min(len(ts.forward_hip_shift_norm), c_i + 4)]
    fwd_jump = (
        None
        if len(fwd_slice) == 0 or np.all(np.isnan(fwd_slice))
        else float(np.nanmax(fwd_slice))
    )

    impact_wrist_vis = float(visibility[c_i, LM[f"{dom}_wrist"]])
    trophy_knee_vis = float(
        max(visibility[t_i, LM[f"{non}_knee"]], visibility[t_i, LM[f"{dom}_knee"]])
    )

    return ServeSummaryMetrics(
        trophy_min_knee_deg=_safe_val(ts.min_knee_deg, t_i),
        trophy_front_knee_deg=_safe_val(ts.front_knee_deg, t_i),
        trophy_back_knee_deg=_safe_val(ts.back_knee_deg, t_i),
        trophy_shoulder_tilt_deg=_safe_val(ts.shoulder_tilt_deg, t_i),
        racket_drop_wrist_depth_norm=_safe_val(ts.wrist_rel_shoulder_norm, d_i),
        racket_drop_elbow_deg=_safe_val(ts.elbow_2d_deg, d_i),
        impact_elbow_2d_deg=_safe_val(ts.elbow_2d_deg, c_i),
        impact_elbow_3d_deg=_safe_val(ts.elbow_3d_deg, c_i),
        impact_arm_trunk_2d_deg=_safe_val(ts.arm_trunk_2d_deg, c_i),
        impact_arm_trunk_3d_deg=_safe_val(ts.arm_trunk_3d_deg, c_i),
        impact_wrist_height_norm=_safe_val(ts.wrist_height_norm, c_i),
        leg_drive_jump_norm=leg_drive_jump,
        forward_jump_norm=fwd_jump,
        trophy_to_drop_ms=phases.trophy_to_drop_ms,
        drop_to_impact_ms=phases.drop_to_impact_ms,
        impact_wrist_visibility=impact_wrist_vis,
        trophy_knee_visibility=trophy_knee_vis,
    )
