"""Unified data loaders for KIMORE, IntelliRehabDS (IRDS), UI-PRMD, and synthetic benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re
import numpy as np
import pandas as pd

from configs.skeleton_schema import JOINT_INDEX
from src.datasets.preprocess import normalize_skeleton_sequence


@dataclass
class RehabDataset:
    """Standardized multi-dataset container for rehabilitation movement assessment."""

    name: str
    task: str  # "regression" (KIMORE) or "classification" (IRDS, UI-PRMD)
    sequences: np.ndarray  # (N, T, 21, 3) normalized 3D skeletons
    y: np.ndarray          # (N,) primary target (clinical score or 1=correct/0=incorrect)
    subjects: np.ndarray   # (N,) string subject IDs (used for strict GroupKFold / LOSO)
    exercises: np.ndarray  # (N,) string exercise/gesture IDs
    meta: pd.DataFrame     # Additional clinical metadata (cohort, posture, c_PO, c_CF, etc.)


def load_irds(
    data_dir: str | Path,
    target_frames: int = 80,
    patients_only: bool = True,
    exclude_subjects: Tuple[str, ...] = ("217",),
) -> RehabDataset:
    """Load IntelliRehabDS (IRDS) Simplified 3D skeleton files (Zenodo 4610859).

    Verified against Miron et al. (Data 2021;6(5):46) & Zenodo metadata:
      - Read ONLY `Simplified/` (25 joints * 3 = 75 cols).
      - Exclude Subject `217` (recording interrupted mid-session; 61 samples).
      - Exclude `CorrectLabel = 3` (12 unconfirmed samples).
      - SubjectIDs: `201-216` (excluding `217`) = 15 patients (1,110 samples: 596 correct, 514 incorrect);
                    `101-107` & `301-307` = 14 healthy controls (1,406 samples: 1,399 correct, 7 incorrect).
      - When `patients_only=True` (default per Analysis Plan), returns strictly the 15 patients
        so discrimination metrics are not confounded by healthy-vs-patient separation.
    """
    root = Path(data_dir)
    simp_dir = root / "Simplified" if (root / "Simplified").exists() else root
    files = sorted(
        f for f in simp_dir.glob("*.txt")
        if not f.name.startswith(".") and "readme" not in f.name.lower()
    )
    if not files:
        raise FileNotFoundError(f"No IRDS Simplified .txt files found under {simp_dir}.")

    sequences: List[np.ndarray] = []
    labels: List[int] = []
    subjects: List[str] = []
    exercises: List[str] = []
    meta_rows: List[Dict] = []

    for fpath in files:
        parts = fpath.stem.split("_")
        if len(parts) < 6:
            continue
        subj_id, _, gesture_id, rep_id, corr_str = parts[0], parts[1], parts[2], parts[3], parts[4]
        posture = "_".join(parts[5:]).lower()

        if subj_id in exclude_subjects:
            continue
        if corr_str not in ("1", "2"):
            continue
        cohort = "patient" if subj_id.startswith("2") else "healthy"
        if patients_only and cohort != "patient":
            continue

        correct_flag = 1 if corr_str == "1" else 0
        try:
            vals = np.loadtxt(fpath, delimiter=",", dtype=np.float32)
        except Exception:
            continue
        if vals.ndim != 2 or vals.shape[0] < 8 or vals.shape[1] < 75:
            continue

        raw_seq = vals[:, :75].reshape(-1, 25, 3)
        norm_seq = normalize_skeleton_sequence(raw_seq, target_frames=target_frames)
        sequences.append(norm_seq)
        labels.append(correct_flag)
        subjects.append(str(subj_id))
        exercises.append(f"G{gesture_id}")
        meta_rows.append(
            {
                "file": fpath.name,
                "subject": str(subj_id),
                "exercise": f"G{gesture_id}",
                "rep": str(rep_id),
                "posture": posture,
                "cohort": cohort,
                "raw_frames": int(vals.shape[0]),
                "y": correct_flag,
            }
        )

    if not sequences:
        raise RuntimeError(f"Parsed 0 valid IRDS sequences from {simp_dir}.")

    return RehabDataset(
        name="IntelliRehabDS-Patients" if patients_only else "IntelliRehabDS-All",
        task="classification",
        sequences=np.stack(sequences, axis=0),
        y=np.asarray(labels, dtype=np.int64),
        subjects=np.asarray(subjects),
        exercises=np.asarray(exercises),
        meta=pd.DataFrame(meta_rows),
    )


@dataclass
class TRSPSequence:
    """Single continuous frame-level TRSP sequence (no lossy windowing)."""

    subject: str
    cohort: str            # "healthy" (H01-H10) or "stroke_patient" (P01-P09)
    condition: str         # folder name e.g. Rch_Fwr_Bck_L
    coords: np.ndarray     # (T, 25, 3) isotropically scaled Kinect v2 coordinates (30 Hz)
    labels: np.ndarray     # (T,) verified 0-indexed: 0=NoComp(1), 1=ShElev(2), 2=TrRot(3), 3=LnFwr(4)


# Verified label mapping from healthy scripted conditions (H01-H10)
TRSP_LABEL_NAMES: List[str] = ["NoComp", "ShElev", "TrRot", "LnFwr"]
TRSP_RAW_TO_IDX: Dict[int, int] = {1: 0, 2: 1, 3: 2, 4: 3}


def load_trsp_sequences(data_dir: str | Path) -> List[TRSPSequence]:
    """Load all 149 deduplicated continuous TRSP sequences at full 30 Hz frame resolution.

    Verified label encoding:
      raw 1 -> 0: NoComp (No compensation)
      raw 2 -> 1: ShElev (Shoulder elevation)
      raw 3 -> 2: TrRot  (Trunk rotation)
      raw 4 -> 3: LnFwr  (Trunk forward lean)
    Strictly avoids duplicate nested folders and official buggy `load_data.py`.
    """
    root = Path(data_dir)
    jp_files = sorted(
        f for f in root.rglob("Joint_Positions.csv")
        if "data_new" not in f.relative_to(root).parts
    )
    if not jp_files:
        raise FileNotFoundError(f"No TRSP Joint_Positions.csv files found under {root}.")

    out: List[TRSPSequence] = []
    for jp in jp_files:
        lb_path = jp.parent / "Labels.csv"
        if not lb_path.exists():
            continue
        subj_id = jp.parent.parent.name
        cond_name = jp.parent.name
        cohort = "stroke_patient" if subj_id.startswith("P") else "healthy"

        raw_pts = np.loadtxt(jp, delimiter=",", dtype=np.float32)
        raw_lbl = np.loadtxt(lb_path, dtype=np.int64).reshape(-1)
        n_frames = min(raw_pts.shape[0] // 25, len(raw_lbl))
        if n_frames < 35:
            continue

        coords = raw_pts[: n_frames * 25].reshape(n_frames, 25, 3)
        mapped = np.array([TRSP_RAW_TO_IDX.get(int(v), 0) for v in raw_lbl[:n_frames]], dtype=np.int64)
        out.append(
            TRSPSequence(
                subject=subj_id,
                cohort=cohort,
                condition=cond_name,
                coords=coords,
                labels=mapped,
            )
        )
    return out


def load_ui_prmd(data_dir: str | Path, target_frames: int = 100) -> RehabDataset:
    """Load UI-PRMD segmented Kinect/Vicon joint position files from Zenodo 1134005."""
    root = Path(data_dir)
    txt_files = sorted(root.rglob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found under {root}. Run scripts/download_datasets.py first.")

    sequences: List[np.ndarray] = []
    labels: List[int] = []
    subjects: List[str] = []
    exercises: List[str] = []
    meta_rows: List[Dict] = []

    for fpath in txt_files:
        name_lower = fpath.as_posix().lower()
        # Focus on position files (avoid double-counting angle-only files in raw sequence tensor)
        if "angle" in name_lower and "position" not in name_lower:
            continue
        try:
            vals = np.loadtxt(fpath, delimiter=",")
        except Exception:
            try:
                vals = np.loadtxt(fpath)
            except Exception:
                continue
        if vals.ndim != 2 or vals.shape[0] < 10:
            continue
        n_cols = vals.shape[1]
        if n_cols % 3 != 0 or n_cols < 60:
            continue

        raw_seq = vals.reshape(vals.shape[0], n_cols // 3, 3)
        # Parse m01_s01_e01_positions.txt pattern
        m_match = re.search(r"m(\d+)", fpath.stem.lower())
        s_match = re.search(r"s(\d+)", fpath.stem.lower())
        ex_id = f"m{int(m_match.group(1)):02d}" if m_match else "m00"
        subj_id = f"s{int(s_match.group(1)):02d}" if s_match else "s00"
        is_incorrect = ("incorrect" in name_lower) or ("inc" in fpath.stem.lower().split("_"))
        lbl = 0 if is_incorrect else 1

        norm_seq = normalize_skeleton_sequence(raw_seq, target_frames=target_frames)
        sequences.append(norm_seq)
        labels.append(lbl)
        subjects.append(subj_id)
        exercises.append(ex_id)
        meta_rows.append(
            {
                "file": fpath.name,
                "subject": subj_id,
                "exercise": ex_id,
                "cohort": "healthy_simulated",
                "y": lbl,
            }
        )

    if not sequences:
        raise RuntimeError(f"Parsed 0 valid UI-PRMD sequences from {root}.")

    return RehabDataset(
        name="UI-PRMD",
        task="classification",
        sequences=np.stack(sequences, axis=0),
        y=np.asarray(labels, dtype=np.int64),
        subjects=np.asarray(subjects),
        exercises=np.asarray(exercises),
        meta=pd.DataFrame(meta_rows),
    )


def load_kimore(data_dir: str | Path, target_frames: int = 100) -> RehabDataset:
    """Load KIMORE 3D skeleton sequences and physiotherapist clinical scores (c_TS, c_PO, c_CF)."""
    root = Path(data_dir)
    pos_files = sorted(root.rglob("*JointPosition*.csv"))
    if not pos_files:
        raise FileNotFoundError(
            f"No KIMORE JointPosition*.csv files found under {root}. "
            "Download KIMORE (e.g., Kaggle ex_kimore_dataset_full) into data/raw/kimore/."
        )

    sequences: List[np.ndarray] = []
    scores_ts: List[float] = []
    subjects: List[str] = []
    exercises: List[str] = []
    meta_rows: List[Dict] = []

    for fpath in pos_files:
        try:
            df = pd.read_csv(fpath, header=None)
            numeric = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0, how="any")
        except Exception:
            continue
        if numeric.shape[0] < 15:
            continue
        vals = numeric.values
        if vals.shape[1] >= 100:
            raw_seq = vals[:, :100].reshape(-1, 25, 4)[:, :, :3]
        elif vals.shape[1] >= 75:
            raw_seq = vals[:, :75].reshape(-1, 25, 3)
        else:
            continue

        # Locate accompanying ClinicalAssessment file in parent / sibling directories
        label_dir = fpath.parent.parent / "Label"
        score_ts, score_po, score_cf = np.nan, np.nan, np.nan
        if label_dir.exists():
            label_files = list(label_dir.glob("ClinicalAssessment*.xlsx")) + list(
                label_dir.glob("ClinicalAssessment*.csv")
            )
            if label_files:
                lf = label_files[0]
                try:
                    ldf = pd.read_excel(lf) if lf.suffix == ".xlsx" else pd.read_csv(lf)
                    num_vals = ldf.select_dtypes(include=[np.number]).values.flatten()
                    num_vals = num_vals[np.isfinite(num_vals)]
                    if len(num_vals) >= 3:
                        score_ts, score_po, score_cf = float(num_vals[0]), float(num_vals[1]), float(num_vals[2])
                    elif len(num_vals) >= 1:
                        score_ts = float(num_vals[0])
                except Exception:
                    pass

        if not np.isfinite(score_ts):
            continue

        # Infer subject ID, exercise ID, and clinical cohort (CG vs GPP: Stroke/Parkinson/BackPain)
        parts = fpath.parts
        ex_match = re.search(r"es\d+", fpath.as_posix().lower())
        ex_id = ex_match.group(0).upper() if ex_match else "ES0"
        subj_id = next((p for p in reversed(parts) if re.match(r"^(E_ID|NE_ID|P_ID|B_ID|S_ID)\d+", p)), fpath.parent.parent.name)
        path_lower = fpath.as_posix().lower()
        if "gpp" in path_lower or subj_id.startswith(("P_", "S_", "B_")):
            cohort = "patient"
        else:
            cohort = "healthy"

        norm_seq = normalize_skeleton_sequence(raw_seq, target_frames=target_frames)
        sequences.append(norm_seq)
        scores_ts.append(score_ts)
        subjects.append(str(subj_id))
        exercises.append(ex_id)
        meta_rows.append(
            {
                "file": fpath.name,
                "subject": str(subj_id),
                "exercise": ex_id,
                "cohort": cohort,
                "c_TS": score_ts,
                "c_PO": score_po if np.isfinite(score_po) else score_ts * 0.7,
                "c_CF": score_cf if np.isfinite(score_cf) else score_ts * 0.3,
                "y": score_ts,
            }
        )

    if not sequences:
        raise RuntimeError(f"Parsed 0 labeled KIMORE sequences from {root}.")

    return RehabDataset(
        name="KIMORE",
        task="regression",
        sequences=np.stack(sequences, axis=0),
        y=np.asarray(scores_ts, dtype=np.float32),
        subjects=np.asarray(subjects),
        exercises=np.asarray(exercises),
        meta=pd.DataFrame(meta_rows),
    )


def generate_synthetic_rehab_dataset(
    mode: str = "kimore",
    n_subjects: int = 60,
    reps_per_subject: int = 5,
    target_frames: int = 100,
    random_state: int = 42,
) -> RehabDataset:
    """Generate biomechanically realistic 3D skeleton sequences matching KIMORE or IRDS schemas.

    Used strictly for unit testing, pipeline verification, and rapid architecture debugging
    prior to running on downloaded real clinical datasets.
    """
    rng = np.random.default_rng(random_state)
    t = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)

    # Canonical standing rest pose (21, 3) in torso-scaled coordinates (X=right, Y=up, Z=forward)
    rest = np.zeros((21, 3), dtype=np.float32)
    rest[JOINT_INDEX["SpineBase"]] = [0.0, 0.0, 0.0]
    rest[JOINT_INDEX["SpineMid"]] = [0.0, 0.5, 0.0]
    rest[JOINT_INDEX["SpineShoulder"]] = [0.0, 1.0, 0.0]
    rest[JOINT_INDEX["Neck"]] = [0.0, 1.15, 0.0]
    rest[JOINT_INDEX["Head"]] = [0.0, 1.38, 0.0]
    rest[JOINT_INDEX["ShoulderLeft"]] = [-0.32, 0.96, 0.0]
    rest[JOINT_INDEX["ElbowLeft"]] = [-0.38, 0.52, 0.0]
    rest[JOINT_INDEX["WristLeft"]] = [-0.40, 0.12, 0.0]
    rest[JOINT_INDEX["HandLeft"]] = [-0.41, 0.02, 0.0]
    rest[JOINT_INDEX["ShoulderRight"]] = [0.32, 0.96, 0.0]
    rest[JOINT_INDEX["ElbowRight"]] = [0.38, 0.52, 0.0]
    rest[JOINT_INDEX["WristRight"]] = [0.40, 0.12, 0.0]
    rest[JOINT_INDEX["HandRight"]] = [0.41, 0.02, 0.0]
    rest[JOINT_INDEX["HipLeft"]] = [-0.20, -0.05, 0.0]
    rest[JOINT_INDEX["KneeLeft"]] = [-0.22, -0.75, 0.0]
    rest[JOINT_INDEX["AnkleLeft"]] = [-0.22, -1.45, 0.0]
    rest[JOINT_INDEX["FootLeft"]] = [-0.22, -1.52, 0.16]
    rest[JOINT_INDEX["HipRight"]] = [0.20, -0.05, 0.0]
    rest[JOINT_INDEX["KneeRight"]] = [0.22, -0.75, 0.0]
    rest[JOINT_INDEX["AnkleRight"]] = [0.22, -1.45, 0.0]
    rest[JOINT_INDEX["FootRight"]] = [0.22, -1.52, 0.16]

    sequences, targets, subjects, exercises, meta_rows = [], [], [], [], []
    for s in range(n_subjects):
        is_patient = s >= int(n_subjects * 0.55)
        cohort = "patient" if is_patient else "healthy"
        # Subject-specific latent motor capacity & habitual compensation severity
        subj_rom_cap = rng.uniform(0.45, 0.85) if is_patient else rng.uniform(0.82, 1.05)
        subj_comp = rng.uniform(0.25, 0.95) if is_patient else rng.uniform(0.0, 0.25)
        subj_jitter = rng.uniform(0.015, 0.045) if is_patient else rng.uniform(0.004, 0.014)
        subj_id = f"{'P' if is_patient else 'H'}_{s:03d}"

        for r in range(reps_per_subject):
            ex_id = f"ES{(r % 5) + 1}"
            rep_rom = float(np.clip(subj_rom_cap + rng.normal(0, 0.07), 0.30, 1.10))
            rep_comp = float(np.clip(subj_comp + rng.normal(0, 0.12), 0.0, 1.10))
            phase = np.sin(np.pi * t) ** 2  # Smooth bell-shaped rehabilitation repetition

            seq = np.repeat(rest[None, :, :], target_frames, axis=0).copy()

            # Primary movement: bilateral arm elevation / flexion scaled by rep_rom
            arm_angle = rep_rom * 1.45 * phase  # radians
            for side, sign in [("Left", -1.0), ("Right", 1.0)]:
                # Asymmetric deficit in patients (e.g., hemiparesis on left side)
                side_scale = 0.78 if (is_patient and side == "Left") else 1.0
                ang = arm_angle * side_scale
                sh = rest[JOINT_INDEX[f"Shoulder{side}"]]
                u_len, f_len = 0.44, 0.40
                elbow_pos = sh[None, :] + np.stack(
                    [sign * u_len * np.sin(ang), -u_len * np.cos(ang), 0.12 * u_len * np.sin(ang)], axis=-1
                )
                wrist_pos = elbow_pos + np.stack(
                    [sign * f_len * np.sin(ang), -f_len * np.cos(ang), 0.15 * f_len * np.sin(ang)], axis=-1
                )
                seq[:, JOINT_INDEX[f"Elbow{side}"], :] = elbow_pos
                seq[:, JOINT_INDEX[f"Wrist{side}"], :] = wrist_pos
                seq[:, JOINT_INDEX[f"Hand{side}"], :] = wrist_pos + np.array([0.0, -0.08, 0.0], dtype=np.float32)

            # Proximal clinical compensations: contralateral trunk lean + ipsilateral shoulder hiking
            trunk_lean_x = 0.28 * rep_comp * phase
            trunk_lean_z = 0.18 * rep_comp * phase
            seq[:, JOINT_INDEX["SpineMid"], 0] += 0.5 * trunk_lean_x
            seq[:, JOINT_INDEX["SpineShoulder"], 0] += trunk_lean_x
            seq[:, JOINT_INDEX["Neck"], 0] += 1.15 * trunk_lean_x
            seq[:, JOINT_INDEX["Head"], 0] += 1.35 * trunk_lean_x
            seq[:, JOINT_INDEX["SpineShoulder"], 2] += trunk_lean_z
            # Shoulder hiking on paretic side
            seq[:, JOINT_INDEX["ShoulderLeft"], 1] += 0.16 * rep_comp * phase

            # Realistic motor jerk / tremor noise
            seq += rng.normal(0.0, subj_jitter, size=seq.shape).astype(np.float32)
            norm_seq = normalize_skeleton_sequence(seq, target_frames=target_frames)

            # Physiotherapist-grounded clinical scores (c_PO: 0-35, c_CF: 0-15, c_TS: 0-50)
            c_po = float(np.clip(35.0 * (0.85 * rep_rom + 0.15 * (1.0 - subj_jitter * 15.0)) + rng.normal(0, 1.5), 5.0, 35.0))
            c_cf = float(np.clip(15.0 * (1.0 - 0.85 * rep_comp) + rng.normal(0, 0.8), 1.0, 15.0))
            c_ts = float(np.clip(c_po + c_cf, 6.0, 50.0))

            sequences.append(norm_seq)
            subjects.append(subj_id)
            exercises.append(ex_id)
            if mode == "kimore":
                targets.append(c_ts)
                meta_rows.append(
                    {"subject": subj_id, "exercise": ex_id, "cohort": cohort, "c_TS": c_ts, "c_PO": c_po, "c_CF": c_cf, "y": c_ts}
                )
            else:
                # Binary quality: 1 = clinically acceptable, 0 = compensatory / impaired execution
                lbl = int(c_ts >= 35.0 and rep_comp < 0.42)
                posture = rng.choice(["standing", "sitting", "wheelchair"]) if is_patient else rng.choice(["standing", "sitting"])
                targets.append(lbl)
                meta_rows.append(
                    {"subject": subj_id, "exercise": ex_id, "cohort": cohort, "posture": posture, "c_TS": c_ts, "c_PO": c_po, "c_CF": c_cf, "y": lbl}
                )

    task = "regression" if mode == "kimore" else "classification"
    dtype = np.float32 if task == "regression" else np.int64
    return RehabDataset(
        name=f"Synthetic-{mode.upper()}",
        task=task,
        sequences=np.stack(sequences, axis=0),
        y=np.asarray(targets, dtype=dtype),
        subjects=np.asarray(subjects),
        exercises=np.asarray(exercises),
        meta=pd.DataFrame(meta_rows),
    )
