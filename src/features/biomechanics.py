"""Clinical biomechanical prior extractor & joint-level compensation diagnostics.

Explicitly disentangles every rehabilitation repetition into:
1. Primary Movement Features (f_PO): target joint ROM, angular velocity, movement
   smoothness (Log Dimensionless Jerk, LDLJ), and bilateral symmetry.
2. Proximal Compensation Features (f_CF): coronal trunk lateral lean, sagittal trunk
   flexion/extension sway, pelvic obliquity, ipsilateral shoulder hiking, and head tilt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from configs.skeleton_schema import BILATERAL_PAIRS, CLINICAL_ANGLE_TRIPLETS, JOINT_INDEX


@dataclass
class BiomechFeatureBundle:
    """Disentangled biomechanical representation for a batch of sequences."""

    f_po: np.ndarray            # (N, D_po) Primary movement kinematics
    f_cf: np.ndarray            # (N, D_cf) Proximal compensation deviations
    f_all: np.ndarray           # (N, D_po + D_cf) Concatenated feature matrix
    po_names: List[str]
    cf_names: List[str]
    all_names: List[str]


def _compute_joint_angle_series(seq: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    """Compute anatomical angle (degrees) at vertex joint b formed by vectors b->a and b->c."""
    v1 = seq[:, a, :] - seq[:, b, :]
    v2 = seq[:, c, :] - seq[:, b, :]
    n1 = np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8
    n2 = np.linalg.norm(v2, axis=1, keepdims=True) + 1e-8
    cos_ang = np.sum((v1 / n1) * (v2 / n2), axis=1)
    return np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))).astype(np.float32)


def _log_dimensionless_jerk(pos_series: np.ndarray, dt: float = 1.0 / 30.0) -> float:
    """Compute Log Dimensionless Jerk (LDLJ) — gold-standard neurorehab smoothness metric.

    Higher (less negative) LDLJ indicates smoother, more coordinated motor control.
    """
    vel = np.gradient(pos_series, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)

    speed = np.linalg.norm(vel, axis=1)
    v_peak = float(np.max(speed)) + 1e-6
    duration = pos_series.shape[0] * dt
    jerk_sq_int = float(np.sum(np.sum(jerk ** 2, axis=1)) * dt)
    dlj = (duration ** 3 / (v_peak ** 2)) * jerk_sq_int + 1e-8
    return float(-np.log(dlj))


def compute_compensation_traces(seq: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute frame-by-frame clinical compensation trajectories (length T) for interpretability."""
    spine_base = seq[:, JOINT_INDEX["SpineBase"], :]
    spine_sh = seq[:, JOINT_INDEX["SpineShoulder"], :]
    trunk_vec = spine_sh - spine_base  # Ideal upright is roughly (0, +1, 0)

    # Coronal trunk lateral lean (degrees from vertical Y axis in X-Y plane)
    trunk_lat_deg = np.degrees(np.arctan2(trunk_vec[:, 0], np.maximum(trunk_vec[:, 1], 1e-4)))
    # Sagittal trunk flexion/extension lean (degrees in Z-Y plane)
    trunk_sag_deg = np.degrees(np.arctan2(trunk_vec[:, 2], np.maximum(trunk_vec[:, 1], 1e-4)))

    # Shoulder hiking asymmetry: vertical Y difference between left and right shoulders
    sh_l_y = seq[:, JOINT_INDEX["ShoulderLeft"], 1]
    sh_r_y = seq[:, JOINT_INDEX["ShoulderRight"], 1]
    shoulder_hike_asym = sh_l_y - sh_r_y

    # Pelvic obliquity: vertical Y difference between left and right hips
    hip_l_y = seq[:, JOINT_INDEX["HipLeft"], 1]
    hip_r_y = seq[:, JOINT_INDEX["HipRight"], 1]
    pelvic_obliquity = hip_l_y - hip_r_y

    # Head lateral deviation relative to SpineShoulder
    head_offset_x = seq[:, JOINT_INDEX["Head"], 0] - spine_sh[:, 0]

    # Axial trunk rotation (degrees in horizontal X-Z plane: shoulder line vs hip line)
    sh_vec_xz = seq[:, JOINT_INDEX["ShoulderRight"], [0, 2]] - seq[:, JOINT_INDEX["ShoulderLeft"], [0, 2]]
    hip_vec_xz = seq[:, JOINT_INDEX["HipRight"], [0, 2]] - seq[:, JOINT_INDEX["HipLeft"], [0, 2]]
    sh_ang = np.arctan2(sh_vec_xz[:, 1], sh_vec_xz[:, 0])
    hip_ang = np.arctan2(hip_vec_xz[:, 1], hip_vec_xz[:, 0])
    trunk_rot_deg = np.degrees(np.arctan2(np.sin(sh_ang - hip_ang), np.cos(sh_ang - hip_ang)))

    # Independent ipsilateral shoulder elevation relative to SpineShoulder (captures unilateral hiking)
    sh_l_rel_y = sh_l_y - spine_sh[:, 1]
    sh_r_rel_y = sh_r_y - spine_sh[:, 1]

    return {
        "trunk_lateral_lean_deg": trunk_lat_deg.astype(np.float32),
        "trunk_sagittal_lean_deg": trunk_sag_deg.astype(np.float32),
        "trunk_axial_rot_deg": trunk_rot_deg.astype(np.float32),
        "shoulder_hiking_asym": shoulder_hike_asym.astype(np.float32),
        "shoulder_left_rel_y": sh_l_rel_y.astype(np.float32),
        "shoulder_right_rel_y": sh_r_rel_y.astype(np.float32),
        "pelvic_obliquity": pelvic_obliquity.astype(np.float32),
        "head_lateral_offset": head_offset_x.astype(np.float32),
    }


def extract_biomechanical_features(sequences: np.ndarray, fps: float = 30.0) -> BiomechFeatureBundle:
    """Extract disentangled Primary Movement (f_PO) and Proximal Compensation (f_CF) features."""
    dt = 1.0 / fps
    n_samples = sequences.shape[0]

    po_names: List[str] = []
    for ang_name in CLINICAL_ANGLE_TRIPLETS:
        po_names.extend([f"{ang_name}_rom", f"{ang_name}_max", f"{ang_name}_peak_vel"])
    for limb_joint in ["WristLeft", "WristRight", "AnkleLeft", "AnkleRight"]:
        po_names.extend([f"{limb_joint}_ldlj", f"{limb_joint}_path_len"])
    for left_name, right_name in BILATERAL_PAIRS:
        po_names.append(f"asym_{left_name}_{right_name}_y_range")

    cf_names: List[str] = [
        "trunk_lat_max_abs_deg",
        "trunk_lat_rms_deg",
        "trunk_sag_max_abs_deg",
        "trunk_sag_rms_deg",
        "trunk_sag_mean_deg",
        "trunk_sag_range_deg",
        "trunk_rot_max_abs_deg",
        "trunk_rot_rms_deg",
        "trunk_rot_mean_abs_deg",
        "shoulder_hike_max_abs",
        "shoulder_hike_rms",
        "shoulder_l_rel_y_max",
        "shoulder_r_rel_y_max",
        "shoulder_l_rel_y_range",
        "shoulder_r_rel_y_range",
        "pelvic_obliquity_max_abs",
        "pelvic_obliquity_rms",
        "head_lat_max_abs",
        "head_lat_rms",
        "spine_shoulder_sway_xz",
        "trunk_ldlj",
    ]

    f_po = np.zeros((n_samples, len(po_names)), dtype=np.float32)
    f_cf = np.zeros((n_samples, len(cf_names)), dtype=np.float32)

    for i in range(n_samples):
        seq = sequences[i]

        # --- 1. Primary Movement Features (f_PO) ---
        po_vec: List[float] = []
        for _, (a, b, c) in CLINICAL_ANGLE_TRIPLETS.items():
            ang = _compute_joint_angle_series(seq, a, b, c)
            rom = float(np.percentile(ang, 95) - np.percentile(ang, 5))
            ang_max = float(np.percentile(ang, 95))
            ang_vel = float(np.max(np.abs(np.gradient(ang, dt))))
            po_vec.extend([rom, ang_max, ang_vel])

        for limb_joint in ["WristLeft", "WristRight", "AnkleLeft", "AnkleRight"]:
            j_pos = seq[:, JOINT_INDEX[limb_joint], :]
            ldlj = _log_dimensionless_jerk(j_pos, dt=dt)
            path_len = float(np.sum(np.linalg.norm(np.diff(j_pos, axis=0), axis=1)))
            po_vec.extend([ldlj, path_len])

        for left_name, right_name in BILATERAL_PAIRS:
            l_range = float(np.ptp(seq[:, JOINT_INDEX[left_name], 1]))
            r_range = float(np.ptp(seq[:, JOINT_INDEX[right_name], 1]))
            sym_idx = abs(l_range - r_range) / (0.5 * (l_range + r_range) + 1e-4)
            po_vec.append(sym_idx)

        f_po[i] = np.asarray(po_vec, dtype=np.float32)

        # --- 2. Proximal Compensation Features (f_CF) ---
        traces = compute_compensation_traces(seq)
        t_lat = traces["trunk_lateral_lean_deg"]
        t_sag = traces["trunk_sagittal_lean_deg"]
        t_rot = traces["trunk_axial_rot_deg"]
        sh_hk = traces["shoulder_hiking_asym"]
        sh_ly = traces["shoulder_left_rel_y"]
        sh_ry = traces["shoulder_right_rel_y"]
        pelv = traces["pelvic_obliquity"]
        head_x = traces["head_lateral_offset"]

        sh_pos = seq[:, JOINT_INDEX["SpineShoulder"], :]
        sway_xz = float(np.sqrt(np.var(sh_pos[:, 0]) + np.var(sh_pos[:, 2])))
        trunk_ldlj = _log_dimensionless_jerk(sh_pos, dt=dt)

        f_cf[i] = np.asarray(
            [
                float(np.max(np.abs(t_lat))),
                float(np.sqrt(np.mean(t_lat ** 2))),
                float(np.max(np.abs(t_sag))),
                float(np.sqrt(np.mean(t_sag ** 2))),
                float(np.mean(t_sag)),
                float(np.ptp(t_sag)),
                float(np.max(np.abs(t_rot))),
                float(np.sqrt(np.mean(t_rot ** 2))),
                float(np.mean(np.abs(t_rot))),
                float(np.max(np.abs(sh_hk))),
                float(np.sqrt(np.mean(sh_hk ** 2))),
                float(np.max(sh_ly)),
                float(np.max(sh_ry)),
                float(np.ptp(sh_ly)),
                float(np.ptp(sh_ry)),
                float(np.max(np.abs(pelv))),
                float(np.sqrt(np.mean(pelv ** 2))),
                float(np.max(np.abs(head_x))),
                float(np.sqrt(np.mean(head_x ** 2))),
                sway_xz,
                trunk_ldlj,
            ],
            dtype=np.float32,
        )

    f_all = np.concatenate([f_po, f_cf], axis=1)
    return BiomechFeatureBundle(
        f_po=f_po,
        f_cf=f_cf,
        f_all=f_all,
        po_names=po_names,
        cf_names=cf_names,
        all_names=po_names + cf_names,
    )


def generate_compensation_report(
    seq: np.ndarray,
    ref_mean_cf: np.ndarray,
    ref_std_cf: np.ndarray,
) -> Dict[str, object]:
    """Generate therapist-interpretable compensation localization & corrective feedback."""
    traces = compute_compensation_traces(seq)
    single_bundle = extract_biomechanical_features(seq[None, ...])
    z_scores = (single_bundle.f_cf[0] - ref_mean_cf) / np.maximum(ref_std_cf, 1e-4)

    clinical_rules = [
        (
            "trunk_lat_max_abs_deg",
            "trunk_lateral_lean_deg",
            "躯干侧倾代偿 (Trunk lateral lean)",
            "建议保持骨盆与双肩水平，减小躯干向健侧倾斜幅度，可先降低抬举目标高度。",
        ),
        (
            "trunk_sag_max_abs_deg",
            "trunk_sagittal_lean_deg",
            "躯干前后晃动代偿 (Trunk sagittal sway)",
            "建议收紧核心肌群稳定腰背，避免通过仰身或前倾借力完成动作。",
        ),
        (
            "shoulder_hike_max_abs",
            "shoulder_hiking_asym",
            "耸肩/肩胛上提代偿 (Shoulder hiking)",
            "建议在抬臂前主动下沉肩胛骨，避免斜方肌上部过度代偿发力。",
        ),
        (
            "pelvic_obliquity_max_abs",
            "pelvic_obliquity",
            "骨盆倾斜代偿 (Pelvic obliquity)",
            "建议双侧坐骨/双足均匀承重，保持骨盆中立位后再启动肢体运动。",
        ),
    ]

    findings = []
    name_to_idx = {n: idx for idx, n in enumerate(single_bundle.cf_names)}
    for feat_name, trace_key, label, cue in clinical_rules:
        idx = name_to_idx[feat_name]
        z_val = float(z_scores[idx])
        trace = traces[trace_key]
        peak_frame = int(np.argmax(np.abs(trace)))
        peak_val = float(trace[peak_frame])
        findings.append(
            {
                "feature": feat_name,
                "label": label,
                "z_score": z_val,
                "peak_frame_pct": round(100.0 * peak_frame / max(len(trace) - 1, 1), 1),
                "peak_value": round(peak_val, 3),
                "corrective_cue": cue,
            }
        )

    findings.sort(key=lambda x: x["z_score"], reverse=True)
    flagged = [f for f in findings if f["z_score"] >= 1.5]
    return {
        "top_findings": findings[:3],
        "flagged_compensations": flagged,
        "traces": traces,
    }
