"""Signal cleaning, occlusion interpolation, and FPS-adaptive Savitzky-Golay smoothing."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.signal import savgol_filter

from pose_detector import PoseFrame


def _interpolate_1d(arr: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate NaN gaps up to max_gap consecutive frames."""
    out = arr.copy()
    n = len(out)
    valid = ~np.isnan(out)
    if valid.sum() < 2:
        return out

    idx = np.arange(n)
    # Identify NaN runs and only fill runs <= max_gap
    filled = np.interp(idx, idx[valid], out[valid])

    in_gap = False
    gap_start = 0
    for i in range(n):
        if not valid[i] and not in_gap:
            in_gap = True
            gap_start = i
        elif valid[i] and in_gap:
            gap_len = i - gap_start
            if gap_len <= max_gap and gap_start > 0:
                out[gap_start:i] = filled[gap_start:i]
            in_gap = False

    return out


def compute_savgol_window(fps: float, target_ms: float = 65.0) -> int:
    """Pick an odd Savitzky-Golay window (~65 ms) bounded to [5, 21]."""
    raw = int(round((fps * target_ms) / 1000.0))
    win = max(5, min(21, raw))
    if win % 2 == 0:
        win += 1
    return win


def smooth_1d(arr: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    """Smooth a 1D series containing possible NaNs on contiguous valid segments."""
    out = arr.copy()
    n = len(out)
    valid = ~np.isnan(out)
    if valid.sum() < 5:
        return out

    start = None
    for i in range(n + 1):
        is_ok = i < n and valid[i]
        if is_ok and start is None:
            start = i
        elif not is_ok and start is not None:
            seg_len = i - start
            if seg_len >= 5:
                w = min(window, seg_len if seg_len % 2 == 1 else seg_len - 1)
                if w >= polyorder + 2:
                    out[start:i] = savgol_filter(
                        out[start:i], window_length=w, polyorder=polyorder
                    )
            start = None

    return out


def clean_and_smooth_poses(
    pose_frames: List[PoseFrame],
    fps: float,
    min_visibility: float = 0.50,
    max_gap_ms: float = 120.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cleaned & smoothed (landmarks_px, landmarks_world, visibility).

    Shapes:
      landmarks_px:    (N, 33, 2)
      landmarks_world: (N, 33, 3)
      visibility:      (N, 33)
    """
    n = len(pose_frames)
    px = np.full((n, 33, 2), np.nan, dtype=np.float64)
    world = np.full((n, 33, 3), np.nan, dtype=np.float64)
    vis = np.zeros((n, 33), dtype=np.float64)

    for i, pf in enumerate(pose_frames):
        vis[i] = pf.visibility
        if pf.detected:
            px[i] = pf.landmarks_px
            world[i] = pf.landmarks_world
            low_conf = pf.visibility < min_visibility
            px[i, low_conf, :] = np.nan
            world[i, low_conf, :] = np.nan

    max_gap_frames = max(3, int(round((fps * max_gap_ms) / 1000.0)))
    sg_window = compute_savgol_window(fps)

    for j in range(33):
        for c in range(2):
            interp = _interpolate_1d(px[:, j, c], max_gap_frames)
            px[:, j, c] = smooth_1d(interp, window=sg_window, polyorder=2)
        for c in range(3):
            interp = _interpolate_1d(world[:, j, c], max_gap_frames)
            world[:, j, c] = smooth_1d(interp, window=sg_window, polyorder=2)

    return px, world, vis
