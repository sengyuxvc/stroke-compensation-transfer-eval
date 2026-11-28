"""Locked External Validation 1: IntelliRehabDS (15 Patients ONLY, Excluding 217).

Refined per Round-2 review (ANALYSIS_PLAN.md v1.1):
- External Validation 1 retains ONLY zero-shot locked TRSP indicators (no re-training).
- Deletes invalid sample-level Mann-Whitney p-values; reports subject-clustered Bootstrap 95% CI
  and patient-level paired Wilcoxon signed-rank test (n=15 independent patients).
- Explicitly flags `TrLat_p95` and `ShAsym_p95` as exploratory and `baseline_frames=15` as Deviation D1.
- Saves IRDS internal 15-patient LOSO / GroupKFold / Leakage Audit explicitly as Supplementary Material.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import json
from pathlib import Path
import sys
import subprocess
import torch
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.loaders import load_irds
from src.datasets.preprocess import assert_zero_subject_leakage, get_cv_splits
from src.features.biomechanics import extract_biomechanical_features
from src.features.causal_biomechanics import compute_sequence_summary_indicators
from src.models.baselines import build_classical_baselines
from src.models.dual_stream import fit_and_predict_dual_stream


def _subject_boot_binary_ci(
    y_true: np.ndarray, scores: np.ndarray, subjects: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    pt = float(roc_auc_score(y_true, scores))
    uniq = sorted(np.unique(subjects))
    idx_by_s = {s: np.where(subjects == s)[0] for s in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_s[s] for s in pick])
        if len(np.unique(y_true[idx])) == 2:
            vals.append(float(roc_auc_score(y_true[idx], scores[idx])))
    return pt, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    tables_dir = PROJECT_ROOT / "outputs/tables"
    with open(tables_dir / "locked_trsp_params.json") as f:
        locked = json.load(f)

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        git_sha = "uncommitted"

    ds_p = load_irds(PROJECT_ROOT / "data/raw/irds", patients_only=True, exclude_subjects=("217",))
    y_err = (ds_p.y == 0).astype(int)
    stats_cal = locked["healthy_zscore_stats_cal"]
    stats_raw = locked["healthy_zscore_stats_raw"]

    ind_rows = []
    for cal_flag, mode_name, st_dict in [
        (False, "Uncalibrated", stats_raw),
        (True, "Causal-15f-Calibrated (Dev D1)", stats_cal),
    ]:
        summaries = [compute_sequence_summary_indicators(seq, baseline_frames=15, calibrated=cal_flag) for seq in ds_p.sequences]
        sdf = pd.DataFrame(summaries)
        sfx = "cal" if cal_flag else "raw"
        z_sh = (sdf["ShElev_p95"].values - st_dict[f"shelev_{sfx}"]["mean"]) / st_dict[f"shelev_{sfx}"]["std"]
        z_tr = (sdf["TrRot_p95"].values - st_dict[f"trrot_{sfx}"]["mean"]) / st_dict[f"trrot_{sfx}"]["std"]
        z_ln = (sdf["LnFwr_p95"].values - st_dict[f"lnfwr_{sfx}"]["mean"]) / st_dict[f"lnfwr_{sfx}"]["std"]
        sdf["Locked_AnyComp_Z"] = np.maximum.reduce([z_sh, z_tr, z_ln])

        for col_name, role in [
            ("ShElev_p95", "Locked-Primary"),
            ("TrRot_p95", "Locked-Primary"),
            ("LnFwr_p95", "Locked-Primary"),
            ("Locked_AnyComp_Z", "Locked-Primary"),
            ("TrLat_p95", "Exploratory (Dev D2)"),
            ("ShAsym_p95", "Exploratory (Dev D2)"),
        ]:
            vals = sdf[col_name].values
            auc, lo, hi = _subject_boot_binary_ci(y_err, vals, ds_p.subjects)
            # Patient-level paired difference (mean_Incorrect - mean_Correct per patient, n=15 independent units)
            diffs = []
            for pid in sorted(np.unique(ds_p.subjects)):
                m = ds_p.subjects == pid
                if np.any(y_err[m] == 1) and np.any(y_err[m] == 0):
                    diffs.append(float(np.mean(vals[m & (y_err == 1)]) - np.mean(vals[m & (y_err == 0)])))
            diffs_arr = np.asarray(diffs)
            w_p = float(wilcoxon(diffs_arr).pvalue) if len(diffs_arr) >= 6 else float("nan")
            ind_rows.append(
                {
                    "Commit": git_sha,
                    "Role": role,
                    "Mode": mode_name,
                    "Indicator": col_name,
                    "N_Patients": len(diffs_arr),
                    "Patient_MeanDiff_Med_IQR": f"{np.median(diffs_arr):+.3f} [{np.percentile(diffs_arr,25):+.3f}, {np.percentile(diffs_arr,75):+.3f}]",
                    "Patient_AUC": round(auc, 3),
                    "Patient_AUC_95CI": f"{auc:.3f} ({lo:.3f}–{hi:.3f})",
                    "Patient_Paired_Wilcoxon_p": round(w_p, 4),
                }
            )
    ind_df = pd.DataFrame(ind_rows)
    ind_df.to_csv(tables_dir / "irds_extval_locked_indicators.csv", index=False)
    print("\n=== External Validation 1 (IRDS 15 Patients Only): Locked Zero-Shot Indicators (Subject-Level Inference) ===", flush=True)
    print(ind_df.to_string(index=False), flush=True)

    # Copy/move previously generated internal benchmark to explicitly tagged supplementary filename
    old_supp = tables_dir / "irds_extval_patient_only_benchmark.csv"
    new_supp = tables_dir / "supplementary_irds_patient_only_internal_and_leakage.csv"
    if old_supp.exists():
        pd.read_csv(old_supp).to_csv(new_supp, index=False)
        print(f"[Supplementary] Tagged IRDS internal LOSO/leakage table at {new_supp}", flush=True)


if __name__ == "__main__":
    main()
