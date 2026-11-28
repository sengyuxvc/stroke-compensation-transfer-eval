"""Strictly causal frame-by-frame interpretable biomechanical compensation indicators.

Adheres strictly to ANALYSIS_PLAN.md:
- Zero future lookahead: causal personal baseline uses ONLY the first `baseline_frames` (default 30 = 1.0s).
- Verified Kinect v2 coordinate conventions (isotropic shoulder-width scaling in TRSP, torso-scaled in IRDS):
    X = Left -> Right, Y = Up, Z = Depth away from camera (forward lean makes SpineShoulder.z - SpineBase.z NEGATIVE).
- Primary interpretable indicators:
    1. ShElev (Class 1 / raw 2): Shoulder elevation relative to SpineShoulder (`max(y_ShL - y_SS, y_ShR - y_SS)`).
    2. TrRot  (Class 2 / raw 3): Horizontal shoulder-line yaw angle `|atan2(z_ShR - z_ShL, x_ShR - x_ShL)|` (degrees).
    3. LnFwr  (Class 3 / raw 4): Signed forward trunk flexion `atan2(-(z_SS - z_SB), y_SS - y_SB)` (degrees).
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

from configs.skeleton_schema import JOINT_INDEX


def _causal_rolling_mean_std(x: np.ndarray, win: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly backward-looking causal rolling mean and std over [t - win + 1, t]."""
    arr = np.asarray(x, dtype=np.float32)
    t_len = arr.shape[0]
    out_mean = np.empty_like(arr)
    out_std = np.empty_like(arr)
    for t in range(t_len):
        s = max(0, t - win + 1)
        seg = arr[s : t + 1]
        out_mean[t] = np.mean(seg, axis=0)
        out_std[t] = np.std(seg, axis=0)
    return out_mean, out_std


def _wrap_deg(angle_deg: np.ndarray) -> np.ndarray:
    rad = np.radians(angle_deg)
    return np.degrees(np.arctan2(np.sin(rad), np.cos(rad))).astype(np.float32)


def compute_causal_indicators(
    coords: np.ndarray,
    baseline_frames: int = 30,
) -> Dict[str, np.ndarray]:
    """Compute uncalibrated (raw) and causal initial-segment baseline-calibrated indicators.

    Args:
        coords: (T, J>=21, 3) 3D joint positions (isotropically scaled).
        baseline_frames: Fixed initial frames K used strictly as causal personal baseline.
    Returns:
        Dictionary of 1D float32 arrays of shape (T,).
    """
    seq = np.asarray(coords, dtype=np.float32)
    t_len = seq.shape[0]
    k_base = min(baseline_frames, max(5, t_len // 3))
    b = slice(0, k_base)

    # Torso scale from initial baseline ONLY (causal, avoids dividing by future torso length)
    sb = seq[:, JOINT_INDEX["SpineBase"], :]
    ss = seq[:, JOINT_INDEX["SpineShoulder"], :]
    torso_vec = ss - sb
    torso_len_base = float(np.median(np.linalg.norm(torso_vec[b], axis=1)))
    scale = torso_len_base if torso_len_base > 1e-4 else 1.0

    # --- 1. Trunk Forward Lean (LnFwr, degrees; positive = leaning forward toward camera) ---
    lnfwr_raw = np.degrees(np.arctan2(-torso_vec[:, 2], np.maximum(torso_vec[:, 1], 1e-4))).astype(np.float32)
    lnfwr_cal = (lnfwr_raw - float(np.median(lnfwr_raw[b]))).astype(np.float32)

    # Trunk lateral lean (coronal plane, degrees)
    trlat_raw = np.degrees(np.arctan2(torso_vec[:, 0], np.maximum(torso_vec[:, 1], 1e-4))).astype(np.float32)
    trlat_cal = np.abs(trlat_raw - float(np.median(trlat_raw[b]))).astype(np.float32)

    # --- 2. Axial Trunk Rotation (TrRot, degrees; horizontal shoulder-line yaw) ---
    sh_l = seq[:, JOINT_INDEX["ShoulderLeft"], :]
    sh_r = seq[:, JOINT_INDEX["ShoulderRight"], :]
    sh_vec_xz = sh_r[:, [0, 2]] - sh_l[:, [0, 2]]
    sh_yaw_signed = np.degrees(np.arctan2(sh_vec_xz[:, 1], sh_vec_xz[:, 0])).astype(np.float32)
    trrot_raw = np.abs(sh_yaw_signed).astype(np.float32)
    yaw_base = float(np.median(sh_yaw_signed[b]))
    trrot_cal = np.abs(_wrap_deg(sh_yaw_signed - yaw_base)).astype(np.float32)

    # Hip-shoulder relative twist (auxiliary feature for ML comparators)
    hp_l = seq[:, JOINT_INDEX["HipLeft"], :]
    hp_r = seq[:, JOINT_INDEX["HipRight"], :]
    hp_vec_xz = hp_r[:, [0, 2]] - hp_l[:, [0, 2]]
    hp_yaw = np.degrees(np.arctan2(hp_vec_xz[:, 1], hp_vec_xz[:, 0])).astype(np.float32)
    twist_signed = _wrap_deg(sh_yaw_signed - hp_yaw)
    twist_raw = np.abs(twist_signed).astype(np.float32)
    twist_cal = np.abs(_wrap_deg(twist_signed - float(np.median(twist_signed[b])))).astype(np.float32)

    # --- 3. Shoulder Elevation (ShElev, torso-normalized vertical lift relative to SpineShoulder) ---
    sh_l_rel = (sh_l[:, 1] - ss[:, 1]) / scale
    sh_r_rel = (sh_r[:, 1] - ss[:, 1]) / scale
    shelev_raw = np.maximum(sh_l_rel, sh_r_rel).astype(np.float32)

    d_sh_l = sh_l_rel - float(np.median(sh_l_rel[b]))
    d_sh_r = sh_r_rel - float(np.median(sh_r_rel[b]))
    shelev_cal = np.maximum(d_sh_l, d_sh_r).astype(np.float32)

    sh_asym_signed = (sh_l[:, 1] - sh_r[:, 1]) / scale
    sh_asym_raw = np.abs(sh_asym_signed).astype(np.float32)
    sh_asym_cal = np.abs(sh_asym_signed - float(np.median(sh_asym_signed[b]))).astype(np.float32)

    return {
        # Primary 3 indicators (Uncalibrated vs Causal Baseline-Calibrated)
        "shelev_raw": shelev_raw,
        "shelev_cal": shelev_cal,
        "trrot_raw": trrot_raw,
        "trrot_cal": trrot_cal,
        "lnfwr_raw": lnfwr_raw,
        "lnfwr_cal": lnfwr_cal,
        # Auxiliary clinical features for ML/DL comparators
        "trlat_raw": np.abs(trlat_raw).astype(np.float32),
        "trlat_cal": trlat_cal,
        "twist_raw": twist_raw,
        "twist_cal": twist_cal,
        "sh_asym_raw": sh_asym_raw,
        "sh_asym_cal": sh_asym_cal,
        "d_sh_l": d_sh_l.astype(np.float32),
        "d_sh_r": d_sh_r.astype(np.float32),
        "sh_l_rel": sh_l_rel.astype(np.float32),
        "sh_r_rel": sh_r_rel.astype(np.float32),
        "sh_yaw_signed": sh_yaw_signed,
    }


def build_causal_frame_feature_matrix(
    coords: np.ndarray,
    baseline_frames: int = 30,
    calibrated: bool = True,
    context_win: int = 15,
) -> np.ndarray:
    """Build strictly causal frame-level biomechanical feature matrix (T, D) for ML comparators.

    Uses only current frame + backward-looking rolling mean/std over [t - context_win + 1, t].
    """
    ind = compute_causal_indicators(coords, baseline_frames=baseline_frames)
    if calibrated:
        core = np.column_stack(
            [
                ind["shelev_cal"],
                ind["trrot_cal"],
                ind["lnfwr_cal"],
                ind["trlat_cal"],
                ind["twist_cal"],
                ind["sh_asym_cal"],
                ind["d_sh_l"],
                ind["d_sh_r"],
            ]
        )
    else:
        core = np.column_stack(
            [
                ind["shelev_raw"],
                ind["trrot_raw"],
                ind["lnfwr_raw"],
                ind["trlat_raw"],
                ind["twist_raw"],
                ind["sh_asym_raw"],
                ind["sh_l_rel"],
                ind["sh_r_rel"],
            ]
        )

    # Strictly causal 0.5s backward-looking context (mean, std) + causal 1st difference (velocity)
    roll_mean, roll_std = _causal_rolling_mean_std(core, win=context_win)
    vel = np.vstack([np.zeros((1, core.shape[1]), dtype=np.float32), np.diff(core, axis=0)])
    return np.hstack([core, roll_mean, roll_std, vel]).astype(np.float32)


def compute_sequence_summary_indicators(
    coords: np.ndarray,
    baseline_frames: int = 15,
    calibrated: bool = True,
) -> Dict[str, float]:
    """Summarize locked compensation indicators for a single repetition (e.g., IRDS external validation).

    Uses strictly the initial fixed segment (15 frames = 0.5s for short IRDS repetitions, or 30 for long)
    and summarizes 95th-percentile excursion of each locked indicator.
    """
    ind = compute_causal_indicators(coords, baseline_frames=baseline_frames)
    suffix = "cal" if calibrated else "raw"
    return {
        "ShElev_p95": float(np.percentile(ind[f"shelev_{suffix}"], 95)),
        "TrRot_p95": float(np.percentile(ind[f"trrot_{suffix}"], 95)),
        "LnFwr_p95": float(np.percentile(ind[f"lnfwr_{suffix}"], 95)),
        "TrLat_p95": float(np.percentile(ind[f"trlat_{suffix}"], 95)),
        "ShAsym_p95": float(np.percentile(ind[f"sh_asym_{suffix}"], 95)),
    }
