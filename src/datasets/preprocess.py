"""Leakage-controlled preprocessing and subject-disjoint splitting utilities."""

from __future__ import annotations

from typing import Iterator, List, Optional, Tuple
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold

from configs.skeleton_schema import CORE_JOINT_INDICES, JOINT_INDEX


def normalize_skeleton_sequence(
    seq: np.ndarray,
    target_frames: int = 100,
    apply_savgol: bool = True,
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
) -> np.ndarray:
    """Standardize a 3D skeleton sequence to (target_frames, 21, 3).

    Steps:
    1. Keep the 21 core joints shared across KIMORE, IRDS, and UI-PRMD.
    2. Root-center every frame on SpineBase (pelvis) to remove global camera offset.
    3. Scale by median torso length (SpineBase -> SpineShoulder) for height invariance.
    4. Smooth high-frequency sensor jitter with Savitzky-Golay filter.
    5. Resample uniformly in time to `target_frames`.
    """
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected sequence shape (T, J, 3), got {arr.shape}")

    # Pad or slice to canonical 21 core joints
    if arr.shape[1] >= 21:
        arr = arr[:, CORE_JOINT_INDICES, :]
    else:
        padded = np.zeros((arr.shape[0], 21, 3), dtype=np.float32)
        padded[:, : arr.shape[1], :] = arr
        arr = padded

    # Replace NaN/Inf via linear interpolation along time if present
    if not np.all(np.isfinite(arr)):
        t_idx = np.arange(arr.shape[0])
        for j in range(arr.shape[1]):
            for c in range(3):
                col = arr[:, j, c]
                valid = np.isfinite(col)
                if valid.sum() >= 2:
                    arr[:, j, c] = np.interp(t_idx, t_idx[valid], col[valid])
                else:
                    arr[:, j, c] = 0.0

    # 1. Pelvis root-centering
    root_idx = JOINT_INDEX["SpineBase"]
    arr = arr - arr[:, root_idx : root_idx + 1, :]

    # 2. Torso-length scale normalization
    spine_sh_idx = JOINT_INDEX["SpineShoulder"]
    neck_idx = JOINT_INDEX["Neck"]
    torso_vec = arr[:, spine_sh_idx, :]
    torso_len = np.linalg.norm(torso_vec, axis=1)
    if np.median(torso_len) < 1e-4:
        torso_len = np.linalg.norm(arr[:, neck_idx, :], axis=1)
    scale = float(np.median(torso_len))
    if scale > 1e-4:
        arr = arr / scale

    # 3. Savitzky-Golay temporal smoothing
    t_len = arr.shape[0]
    if apply_savgol and t_len >= 5:
        win = min(savgol_window, t_len if t_len % 2 == 1 else t_len - 1)
        win = max(win, 3)
        poly = min(savgol_polyorder, win - 1)
        arr = savgol_filter(arr, window_length=win, polyorder=poly, axis=0).astype(np.float32)

    # 4. Uniform temporal resampling
    if t_len != target_frames:
        old_t = np.linspace(0.0, 1.0, t_len)
        new_t = np.linspace(0.0, 1.0, target_frames)
        flat = arr.reshape(t_len, -1)
        kind = "cubic" if t_len >= 4 else "linear"
        f_interp = interp1d(old_t, flat, axis=0, kind=kind, fill_value="extrapolate")
        arr = f_interp(new_t).reshape(target_frames, 21, 3).astype(np.float32)

    return arr


def get_cv_splits(
    n_samples: int,
    y: np.ndarray,
    groups: np.ndarray,
    task: str = "classification",
    protocol: str = "group_kfold",
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate strictly subject-disjoint splits or intentional leaked splits for auditing.

    Args:
        protocol:
            - "group_kfold": Subject-disjoint K-fold (StratifiedGroupKFold for classification, GroupKFold for regression).
            - "loso": Leave-One-Subject-Out (strictest zero-leakage protocol).
            - "leaked_random": Deliberately ignores subject IDs to quantify leakage inflation (Table 3 audit ONLY).
    """
    unique_groups = np.unique(groups)
    effective_splits = min(n_splits, len(unique_groups))

    if protocol == "loso":
        splitter = LeaveOneGroupOut()
        return list(splitter.split(np.zeros(n_samples), y, groups))

    if protocol == "group_kfold":
        if task in ("classification", "multiclass"):
            try:
                splitter = StratifiedGroupKFold(
                    n_splits=effective_splits, shuffle=True, random_state=random_state
                )
                splits = list(splitter.split(np.zeros(n_samples), y, groups))
                if all(len(np.unique(y[te])) >= 2 for _, te in splits):
                    return splits
            except Exception:
                pass
        splitter = GroupKFold(n_splits=effective_splits)
        return list(splitter.split(np.zeros(n_samples), y, groups))

    if protocol == "leaked_random":
        if task in ("classification", "multiclass"):
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            return list(splitter.split(np.zeros(n_samples), y))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(splitter.split(np.zeros(n_samples)))

    raise ValueError(f"Unknown CV protocol: {protocol}")


def assert_zero_subject_leakage(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    groups: np.ndarray,
) -> None:
    """Hard assertion guaranteeing zero subject overlap between train and test folds."""
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        overlap = set(groups[train_idx]).intersection(set(groups[test_idx]))
        if overlap:
            raise AssertionError(
                f"Subject-level data leakage detected in fold {fold_idx}! Overlapping subjects: {overlap}"
            )
