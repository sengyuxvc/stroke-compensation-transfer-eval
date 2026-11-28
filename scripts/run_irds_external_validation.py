"""Locked One-Shot External Validation 1: IntelliRehabDS (15 Patients ONLY, Excluding 217).

Strictly implements ANALYSIS_PLAN.md Sections 2.2, 4.1, and 5.5:
- Reads ONLY `Simplified/`, excludes Subject `217` (61 interrupted samples) and `CorrectLabel=3` (12 samples).
- Reports healthy controls (14 subjects, 1,406 samples, 7 errors) strictly in descriptive Table 1 ONLY.
- Computes ALL discrimination metrics STRICTLY inside the 15 real patients (1,110 samples: 596 correct, 514 incorrect):
  1. Locked TRSP biomechanical indicators (uncalibrated vs causal baseline-calibrated) without retuning.
  2. Patient-only 5-fold GroupKFold & 15-fold LOSO vs Random-Split Leakage Audit with subject-clustered Bootstrap 95% CI.
  3. Per-patient breakdown for all 15 patients (201-216 excl. 217) + descriptive posture summary (no causal claims).
- Explicitly omits DCA and removes all healthy-vs-patient confounding.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import json
from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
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
    y_true: np.ndarray,
    scores: np.ndarray,
    subjects: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Subject-clustered Bootstrap 95% CI for binary ROC-AUC (resampling 15 patients with replacement)."""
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
    locked_path = tables_dir / "locked_trsp_params.json"
    if not locked_path.exists():
        raise FileNotFoundError("Run scripts/run_trsp_locked_study.py and lock via Git before external validation!")

    with open(locked_path) as f:
        locked = json.load(f)

    # Record Git commit hash to guarantee pre-registered lock traceability
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        git_sha = "uncommitted"
    print(f"[External Validation 1: IRDS Patients] Running under locked commit: {git_sha}", flush=True)

    # 1. Descriptive Table 1 (All 29 valid subjects: 15 patients + 14 healthy, excluding 217 & CorrectLabel=3)
    ds_all = load_irds(PROJECT_ROOT / "data/raw/irds", patients_only=False, exclude_subjects=("217",))
    desc_rows = []
    for col in ["cohort", "posture"]:
        for val, g in ds_all.meta.groupby(col):
            desc_rows.append(
                {
                    "Dimension": col,
                    "Group": val,
                    "Subjects": int(g["subject"].nunique()),
                    "Samples": int(len(g)),
                    "Correct_N": int((g["y"] == 1).sum()),
                    "Incorrect_N": int((g["y"] == 0).sum()),
                    "Incorrect_pct": round(100.0 * float((g["y"] == 0).mean()), 1),
                }
            )
    pd.DataFrame(desc_rows).to_csv(tables_dir / "irds_extval_table1_descriptive.csv", index=False)

    # 2. Strictly Patient-Only Cohort (15 patients, 1,110 repetitions)
    ds_p = load_irds(PROJECT_ROOT / "data/raw/irds", patients_only=True, exclude_subjects=("217",))
    y_err = (ds_p.y == 0).astype(int)  # 1 = incorrect/compensatory execution, 0 = correct execution
    print(f"[IRDS Patients Only] Subjects={len(np.unique(ds_p.subjects))} (excl. 217), N={len(ds_p.y)}, Correct={int((ds_p.y==1).sum())}, Incorrect={int(y_err.sum())}", flush=True)

    # 3. Locked TRSP Biomechanical Indicators evaluated zero-shot on IRDS 15 patients (Correct vs Incorrect)
    # Use raw un-resampled sequence lengths via normalized 80-frame sequences (baseline_frames=15 ~ 0.5s)
    ind_rows = []
    stats_cal = locked["healthy_zscore_stats_cal"]
    stats_raw = locked["healthy_zscore_stats_raw"]

    for cal_flag, mode_name, st_dict in [
        (False, "Uncalibrated", stats_raw),
        (True, "Causal-Calibrated", stats_cal),
    ]:
        summaries = [compute_sequence_summary_indicators(seq, baseline_frames=15, calibrated=cal_flag) for seq in ds_p.sequences]
        sdf = pd.DataFrame(summaries)
        sfx = "cal" if cal_flag else "raw"
        # Locked composite z-score using strictly TRSP healthy mean/std (ZERO retuning on IRDS)
        z_sh = (sdf["ShElev_p95"].values - st_dict[f"shelev_{sfx}"]["mean"]) / st_dict[f"shelev_{sfx}"]["std"]
        z_tr = (sdf["TrRot_p95"].values - st_dict[f"trrot_{sfx}"]["mean"]) / st_dict[f"trrot_{sfx}"]["std"]
        z_ln = (sdf["LnFwr_p95"].values - st_dict[f"lnfwr_{sfx}"]["mean"]) / st_dict[f"lnfwr_{sfx}"]["std"]
        sdf["Locked_AnyComp_Z"] = np.maximum.reduce([z_sh, z_tr, z_ln])

        for col_name in ["ShElev_p95", "TrRot_p95", "LnFwr_p95", "TrLat_p95", "ShAsym_p95", "Locked_AnyComp_Z"]:
            vals = sdf[col_name].values
            v_corr = vals[y_err == 0]
            v_err = vals[y_err == 1]
            auc, lo, hi = _subject_boot_binary_ci(y_err, vals, ds_p.subjects)
            pval = float(mannwhitneyu(v_err, v_corr, alternative="two-sided").pvalue)
            ind_rows.append(
                {
                    "Commit": git_sha,
                    "Mode": mode_name,
                    "Indicator": col_name,
                    "Correct_Median_IQR": f"{np.median(v_corr):.3f} [{np.percentile(v_corr,25):.3f}, {np.percentile(v_corr,75):.3f}]",
                    "Incorrect_Median_IQR": f"{np.median(v_err):.3f} [{np.percentile(v_err,25):.3f}, {np.percentile(v_err,75):.3f}]",
                    "Patient_AUC": round(auc, 3),
                    "Patient_AUC_95CI": f"{auc:.3f} ({lo:.3f}–{hi:.3f})",
                    "MWU_p": f"{pval:.4g}",
                }
            )
    ind_df = pd.DataFrame(ind_rows)
    ind_df.to_csv(tables_dir / "irds_extval_locked_indicators.csv", index=False)
    print("\n=== IRDS External Validation (15 Patients Only): Locked TRSP Indicators (Incorrect vs Correct) ===", flush=True)
    print(ind_df.to_string(index=False), flush=True)

    # 4. Patient-Only Subject-Disjoint LOSO (15-fold) vs Random-Split Leakage Audit
    bundle = extract_biomechanical_features(ds_p.sequences)
    audit_rows = []
    loso_oof_store = {}
    for protocol, n_splits in [("loso", 15), ("group_kfold", 5), ("leaked_random", 5)]:
        splits = get_cv_splits(len(ds_p.y), ds_p.y, ds_p.subjects, task="classification", protocol=protocol, n_splits=n_splits)
        if protocol != "leaked_random":
            assert_zero_subject_leakage(splits, ds_p.subjects)

        for mname, pipe in build_classical_baselines("classification").items():
            oof_p = np.zeros(len(ds_p.y), dtype=np.float32)
            for tr, te in splits:
                pipe.fit(bundle.f_all[tr], ds_p.y[tr])
                oof_p[te] = pipe.predict_proba(bundle.f_all[te])[:, 1]
            # Score for error class = 1 - p(correct)
            auc, lo, hi = _subject_boot_binary_ci(y_err, 1.0 - oof_p, ds_p.subjects)
            y_hat = (oof_p >= 0.5).astype(int)
            mf1 = float(f1_score(ds_p.y, y_hat, average="macro"))
            inc_rec = float(recall_score(y_err, (y_hat == 0).astype(int)))
            audit_rows.append(
                {
                    "Commit": git_sha,
                    "Protocol": protocol,
                    "Model": mname,
                    "Patient_AUC": round(auc, 3),
                    "Patient_AUC_95CI": f"{auc:.3f} ({lo:.3f}–{hi:.3f})",
                    "Macro_F1": round(mf1, 3),
                    "Incorrect_Recall": round(inc_rec, 3),
                }
            )
            if protocol == "loso":
                loso_oof_store[mname] = oof_p

        if protocol in ("group_kfold", "leaked_random"):
            for mname, use_bio in [
                ("ST-GCN (Skeleton Only)", False),
                ("Dual-Stream Biomech-STGCN", True),
            ]:
                oof_p = np.zeros(len(ds_p.y), dtype=np.float32)
                for fi, (tr, te) in enumerate(splits):
                    p, _, _ = fit_and_predict_dual_stream(
                        ds_p.sequences[tr], bundle.f_po[tr], bundle.f_cf[tr], ds_p.y[tr],
                        ds_p.sequences[te], bundle.f_po[te], bundle.f_cf[te],
                        task="classification", use_biomech=use_bio, epochs=18, batch_size=64, mc_samples=8, seed=42 + fi,
                    )
                    oof_p[te] = p
                auc, lo, hi = _subject_boot_binary_ci(y_err, 1.0 - oof_p, ds_p.subjects)
                y_hat = (oof_p >= 0.5).astype(int)
                mf1 = float(f1_score(ds_p.y, y_hat, average="macro"))
                inc_rec = float(recall_score(y_err, (y_hat == 0).astype(int)))
                audit_rows.append(
                    {
                        "Commit": git_sha,
                        "Protocol": protocol,
                        "Model": mname,
                        "Patient_AUC": round(auc, 3),
                        "Patient_AUC_95CI": f"{auc:.3f} ({lo:.3f}–{hi:.3f})",
                        "Macro_F1": round(mf1, 3),
                        "Incorrect_Recall": round(inc_rec, 3),
                    }
                )

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(tables_dir / "irds_extval_patient_only_benchmark.csv", index=False)
    print("\n=== IRDS Patient-Only (N=15, 1,110 Reps) Benchmark & Leakage Audit ===", flush=True)
    print(audit_df.to_string(index=False), flush=True)

    # 5. Per-Patient Breakdown Table (all 15 patients individually, RF LOSO)
    rf_p = loso_oof_store["RF (Biomech)"]
    pp_rows = []
    for pid in sorted(np.unique(ds_p.subjects)):
        m = ds_p.subjects == pid
        postures = ",".join(sorted(ds_p.meta.loc[m, "posture"].unique()))
        ye = y_err[m]
        sc = 1.0 - rf_p[m]
        auc_i = float(roc_auc_score(ye, sc)) if len(np.unique(ye)) == 2 else float("nan")
        rec_i = float(recall_score(ye, (rf_p[m] < 0.5).astype(int), zero_division=0))
        pp_rows.append(
            {
                "Patient": pid,
                "Posture": postures,
                "N_Reps": int(m.sum()),
                "Incorrect_N": int(ye.sum()),
                "RF_LOSO_AUC": round(auc_i, 3) if np.isfinite(auc_i) else np.nan,
                "RF_LOSO_IncRecall": round(rec_i, 3),
            }
        )
    pp_df = pd.DataFrame(pp_rows)
    pp_df.to_csv(tables_dir / "irds_extval_per_patient_15.csv", index=False)
    print("\n=== IRDS Per-Patient Descriptive Breakdown (15 Patients) ===", flush=True)
    print(pp_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
