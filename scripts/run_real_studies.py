"""Real-patient clinical study runner for IntelliRehabDS (IRDS) & Toronto Rehab Stroke Pose (TRSP).

Executes:
  - Study 1 (--study irds): 30 subjects, 2,577 real multi-posture upper-limb exercises
      * Table 1 cohort/posture statistics
      * Strict Subject-Disjoint 5-Fold GroupKFold vs Leaked Random CV audit
      * Ablation: Biomech-only (RF/GBDT/MLP) vs Skeleton-only ST-GCN vs Dual-Stream Biomech-STGCN
      * Subgroup fairness audit (patient vs healthy; standing/chair/wheelchair/sit/stand-frame)
      * Uncertainty-aware 3-zone telerehab triage + Calibration & Decision Curve Analysis (DCA)
  - Study 2 (--study trsp): 19 subjects (10 healthy + 9 real stroke patients), 4-class frame-windowed compensations
      * Exp 2A: Strict Subject-Disjoint 5-Fold GroupKFold (NoComp / LnFwr / ShElev / TrRot) + Leakage Audit
      * Exp 2B: Zero-Shot Cross-Population Transfer (Train ONLY on Healthy H01-H10 -> Test on Real Stroke P01-P09)
      * Confusion matrix, per-class compensation recall, Calibration & DCA
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import argparse
from pathlib import Path
import sys
import time
import torch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.loaders import RehabDataset, load_irds, load_trsp
from src.datasets.preprocess import assert_zero_subject_leakage, get_cv_splits
from src.evaluation.clinical_triage import (
    evaluate_classification,
    evaluate_multiclass,
    evaluate_three_zone_triage,
    plot_confusion_matrix,
    plot_dca_and_calibration,
)
from src.features.biomechanics import extract_biomechanical_features, generate_compensation_report
from src.models.baselines import build_classical_baselines, predict_with_uncertainty
from src.models.dual_stream import fit_and_predict_dual_stream

TRSP_CLASSES = ["NoComp", "LnFwr", "ShElev", "TrRot"]


def _load_or_cache(name: str, data_dir: Path) -> tuple[RehabDataset, dict]:
    cache_path = PROJECT_ROOT / "data/processed" / f"{name}_cache.npz"
    meta_path = PROJECT_ROOT / "data/processed" / f"{name}_meta.csv"
    if cache_path.exists() and meta_path.exists():
        print(f"[Cache] Loading preprocessed {name} from {cache_path}", flush=True)
        z = np.load(cache_path, allow_pickle=True)
        meta = pd.read_csv(meta_path)
        ds = RehabDataset(
            name=str(z["name"]),
            task=str(z["task"]),
            sequences=z["sequences"],
            y=z["y"],
            subjects=z["subjects"].astype(str),
            exercises=z["exercises"].astype(str),
            meta=meta,
        )
        feats = {"f_po": z["f_po"], "f_cf": z["f_cf"], "f_all": z["f_all"]}
        return ds, feats

    t0 = time.time()
    print(f"[Load] Parsing raw {name} from {data_dir} ...", flush=True)
    ds = load_irds(data_dir) if name == "irds" else load_trsp(data_dir)
    print(f"[Load] Parsed {len(ds.y)} samples from {len(np.unique(ds.subjects))} subjects in {time.time()-t0:.1f}s", flush=True)
    t1 = time.time()
    bundle = extract_biomechanical_features(ds.sequences)
    print(f"[Features] Extracted f_PO={bundle.f_po.shape[1]}, f_CF={bundle.f_cf.shape[1]} in {time.time()-t1:.1f}s", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        name=ds.name,
        task=ds.task,
        sequences=ds.sequences,
        y=ds.y,
        subjects=ds.subjects,
        exercises=ds.exercises,
        f_po=bundle.f_po,
        f_cf=bundle.f_cf,
        f_all=bundle.f_all,
    )
    ds.meta.to_csv(meta_path, index=False)
    return ds, {"f_po": bundle.f_po, "f_cf": bundle.f_cf, "f_all": bundle.f_all}


def run_irds_study(epochs: int = 25, n_splits: int = 5) -> None:
    ds, feats = _load_or_cache("irds", PROJECT_ROOT / "data/raw/irds")
    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Real IRDS Cohort & Posture Summary
    t1_rows = []
    for col in ["cohort", "posture"]:
        for val, g in ds.meta.groupby(col):
            t1_rows.append(
                {
                    "Dimension": col,
                    "Group": val,
                    "Subjects": int(g["subject"].nunique()),
                    "Samples": int(len(g)),
                    "Correct_pct": round(100.0 * float((g["y"] == 1).mean()), 1),
                    "Incorrect_pct": round(100.0 * float((g["y"] == 0).mean()), 1),
                }
            )
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(tables_dir / "real_irds_table1_cohort.csv", index=False)
    print("\n=== REAL IRDS Table 1 (Cohort & Posture Distribution) ===", flush=True)
    print(t1_df.to_string(index=False), flush=True)

    all_rows = []
    clean_oof = {}
    for protocol in ["group_kfold", "leaked_random"]:
        print(f"\n--- Real IRDS | Protocol={protocol} ({n_splits}-Fold) ---", flush=True)
        splits = get_cv_splits(len(ds.y), ds.y, ds.subjects, task="classification", protocol=protocol, n_splits=n_splits)
        if protocol != "leaked_random":
            assert_zero_subject_leakage(splits, ds.subjects)

        for mname, pipe in build_classical_baselines("classification").items():
            t0 = time.time()
            oof_p = np.zeros(len(ds.y), dtype=np.float32)
            oof_u = np.zeros(len(ds.y), dtype=np.float32)
            for tr, te in splits:
                pipe.fit(feats["f_all"][tr], ds.y[tr])
                p, u = predict_with_uncertainty(pipe, feats["f_all"][te], "classification")
                oof_p[te], oof_u[te] = p, u
            m = evaluate_classification(ds.y, oof_p)
            tri = evaluate_three_zone_triage(ds.y, oof_p, oof_u, task="classification")
            all_rows.append({"Dataset": "Real-IRDS", "Protocol": protocol, "Model": mname, **m, **tri})
            if protocol == "group_kfold":
                clean_oof[mname] = (oof_p, oof_u)
            print(f"  {mname:34s} | AUC={m['ROC_AUC']:.3f} F1={m['Macro_F1']:.3f} IncRec={m['Incorrect_Recall']:.3f} ECE={m['ECE']:.3f} ({time.time()-t0:.1f}s)", flush=True)

        for mname, use_bio in [
            ("ST-GCN (Skeleton Only)", False),
            ("Dual-Stream Biomech-STGCN (Ours)", True),
        ]:
            t0 = time.time()
            oof_p = np.zeros(len(ds.y), dtype=np.float32)
            oof_u = np.zeros(len(ds.y), dtype=np.float32)
            for f_i, (tr, te) in enumerate(splits):
                p, u, _ = fit_and_predict_dual_stream(
                    ds.sequences[tr], feats["f_po"][tr], feats["f_cf"][tr], ds.y[tr],
                    ds.sequences[te], feats["f_po"][te], feats["f_cf"][te],
                    task="classification", use_biomech=use_bio, epochs=epochs, batch_size=128, mc_samples=10, seed=42 + f_i,
                )
                oof_p[te], oof_u[te] = p, u
            m = evaluate_classification(ds.y, oof_p)
            tri = evaluate_three_zone_triage(ds.y, oof_p, oof_u, task="classification")
            all_rows.append({"Dataset": "Real-IRDS", "Protocol": protocol, "Model": mname, **m, **tri})
            if protocol == "group_kfold":
                clean_oof[mname] = (oof_p, oof_u)
            print(f"  {mname:34s} | AUC={m['ROC_AUC']:.3f} F1={m['Macro_F1']:.3f} IncRec={m['Incorrect_Recall']:.3f} ECE={m['ECE']:.3f} ({time.time()-t0:.1f}s)", flush=True)

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(tables_dir / "real_irds_benchmark_summary.csv", index=False)
    print("\n=== REAL IRDS Benchmark Summary (Saved) ===", flush=True)
    print(res_df.to_string(index=False), flush=True)

    # Subgroup Fairness Audit & Calibration/DCA Plot for Ours
    ours_p, _ = clean_oof["Dual-Stream Biomech-STGCN (Ours)"]
    sub_rows = []
    for col in ["cohort", "posture"]:
        for val, g in ds.meta.groupby(col):
            idx = g.index.values
            m = evaluate_classification(ds.y[idx], ours_p[idx])
            sub_rows.append({"Dimension": col, "Subgroup": val, "N": len(idx), "Incorrect_N": int((ds.y[idx] == 0).sum()), **m})
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(tables_dir / "real_irds_subgroup_audit.csv", index=False)
    print("\n=== REAL IRDS Subgroup Fairness Audit (Cohort & Posture) ===", flush=True)
    print(sub_df.to_string(index=False), flush=True)

    plot_dca_and_calibration(
        y_event=(ds.y == 0).astype(int),
        p_event=1.0 - ours_p,
        title="Real IntelliRehabDS (N=2,577, 30 Subjects): Calibration & Telerehab Triage DCA",
        out_path=figs_dir / "real_irds_calibration_dca.png",
    )

    # Sample compensation report on a real wheelchair patient incorrect repetition
    wc_err = ds.meta[(ds.meta["posture"] == "wheelchair") & (ds.meta["y"] == 0)].index.values
    sample_idx = int(wc_err[0]) if len(wc_err) > 0 else int(np.argmin(ours_p))
    ref_mask = (ds.meta["cohort"] == "healthy").values & (ds.y == 1)
    rep = generate_compensation_report(ds.sequences[sample_idx], feats["f_cf"][ref_mask].mean(axis=0), feats["f_cf"][ref_mask].std(axis=0))
    print(f"\n[Real Patient Case Report | Subject={ds.subjects[sample_idx]}, Posture={ds.meta.loc[sample_idx,'posture']}, Gesture={ds.exercises[sample_idx]}]", flush=True)
    for item in rep["top_findings"]:
        print(f"  - {item['label']}: z={item['z_score']:+.2f}, peak={item['peak_value']} @ {item['peak_frame_pct']}% cycle | {item['corrective_cue']}", flush=True)


def run_trsp_study(epochs: int = 25, n_splits: int = 5) -> None:
    ds, feats = _load_or_cache("trsp", PROJECT_ROOT / "data/raw/trsp")
    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Real TRSP Cohort & 4-Class Compensation Summary
    t1_rows = []
    for cohort, g in ds.meta.groupby("cohort"):
        row = {"Cohort": cohort, "Subjects": int(g["subject"].nunique()), "Windows": int(len(g))}
        for c_i, cname in enumerate(TRSP_CLASSES):
            row[f"{cname}_N"] = int((g["y"] == c_i).sum())
            row[f"{cname}_pct"] = round(100.0 * float((g["y"] == c_i).mean()), 1)
        t1_rows.append(row)
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(tables_dir / "real_trsp_table1_cohort.csv", index=False)
    print("\n=== REAL TRSP Table 1 (Healthy vs Real Stroke Patients, 4-Class Windows) ===", flush=True)
    print(t1_df.to_string(index=False), flush=True)

    # Experiment 2A: 5-Fold Subject-Disjoint GroupKFold vs Leaked Random CV
    all_rows = []
    clean_oof = {}
    for protocol in ["group_kfold", "leaked_random"]:
        print(f"\n--- Real TRSP Exp 2A | Protocol={protocol} ({n_splits}-Fold) ---", flush=True)
        splits = get_cv_splits(len(ds.y), ds.y, ds.subjects, task="multiclass", protocol=protocol, n_splits=n_splits)
        if protocol != "leaked_random":
            assert_zero_subject_leakage(splits, ds.subjects)

        for mname, pipe in build_classical_baselines("multiclass").items():
            t0 = time.time()
            oof_p = np.zeros((len(ds.y), 4), dtype=np.float32)
            oof_u = np.zeros(len(ds.y), dtype=np.float32)
            for tr, te in splits:
                pipe.fit(feats["f_all"][tr], ds.y[tr])
                p, u = predict_with_uncertainty(pipe, feats["f_all"][te], "multiclass")
                oof_p[te], oof_u[te] = p, u
            m = evaluate_multiclass(ds.y, oof_p, oof_u, TRSP_CLASSES)
            all_rows.append({"Experiment": "2A_AllSubjects_CV", "Protocol": protocol, "Model": mname, **m})
            if protocol == "group_kfold":
                clean_oof[mname] = (oof_p, oof_u)
            print(f"  {mname:34s} | MacroF1={m['Macro_F1']:.3f} AnyCompAUC={m['AnyComp_AUC']:.3f} Auto80F1={m['MacroF1_Auto80']:.3f} ({time.time()-t0:.1f}s)", flush=True)

        for mname, use_bio in [
            ("ST-GCN (Skeleton Only)", False),
            ("Dual-Stream Biomech-STGCN (Ours)", True),
        ]:
            t0 = time.time()
            oof_p = np.zeros((len(ds.y), 4), dtype=np.float32)
            oof_u = np.zeros(len(ds.y), dtype=np.float32)
            for f_i, (tr, te) in enumerate(splits):
                p, u, _ = fit_and_predict_dual_stream(
                    ds.sequences[tr], feats["f_po"][tr], feats["f_cf"][tr], ds.y[tr],
                    ds.sequences[te], feats["f_po"][te], feats["f_cf"][te],
                    task="multiclass", num_classes=4, use_biomech=use_bio, epochs=epochs, batch_size=128, mc_samples=10, seed=42 + f_i,
                )
                oof_p[te], oof_u[te] = p, u
            m = evaluate_multiclass(ds.y, oof_p, oof_u, TRSP_CLASSES)
            all_rows.append({"Experiment": "2A_AllSubjects_CV", "Protocol": protocol, "Model": mname, **m})
            if protocol == "group_kfold":
                clean_oof[mname] = (oof_p, oof_u)
            print(f"  {mname:34s} | MacroF1={m['Macro_F1']:.3f} AnyCompAUC={m['AnyComp_AUC']:.3f} Auto80F1={m['MacroF1_Auto80']:.3f} ({time.time()-t0:.1f}s)", flush=True)

    # Experiment 2B: Zero-Shot Cross-Population Transfer (Train ONLY Healthy -> Test ONLY Real Stroke Patients!)
    tr_idx = np.where((ds.meta["cohort"] == "healthy").values)[0]
    te_idx = np.where((ds.meta["cohort"] == "stroke_patient").values)[0]
    print(f"\n--- Real TRSP Exp 2B | Zero-Shot Transfer: Train Healthy (N={len(tr_idx)}) -> Test Real Stroke Patients (N={len(te_idx)}) ---", flush=True)
    transfer_oof = {}

    for mname, pipe in build_classical_baselines("multiclass").items():
        pipe.fit(feats["f_all"][tr_idx], ds.y[tr_idx])
        p, u = predict_with_uncertainty(pipe, feats["f_all"][te_idx], "multiclass")
        m = evaluate_multiclass(ds.y[te_idx], p, u, TRSP_CLASSES)
        all_rows.append({"Experiment": "2B_HealthyToStroke_ZeroShot", "Protocol": "cross_population", "Model": mname, **m})
        transfer_oof[mname] = (p, u)
        print(f"  {mname:34s} | MacroF1={m['Macro_F1']:.3f} AnyCompAUC={m['AnyComp_AUC']:.3f} Rec(LnFwr={m['Rec_LnFwr']:.2f}, ShElev={m['Rec_ShElev']:.2f}, TrRot={m['Rec_TrRot']:.2f})", flush=True)

    for mname, use_bio in [
        ("ST-GCN (Skeleton Only)", False),
        ("Dual-Stream Biomech-STGCN (Ours)", True),
    ]:
        p, u, _ = fit_and_predict_dual_stream(
            ds.sequences[tr_idx], feats["f_po"][tr_idx], feats["f_cf"][tr_idx], ds.y[tr_idx],
            ds.sequences[te_idx], feats["f_po"][te_idx], feats["f_cf"][te_idx],
            task="multiclass", num_classes=4, use_biomech=use_bio, epochs=epochs, batch_size=128, mc_samples=10, seed=42,
        )
        m = evaluate_multiclass(ds.y[te_idx], p, u, TRSP_CLASSES)
        all_rows.append({"Experiment": "2B_HealthyToStroke_ZeroShot", "Protocol": "cross_population", "Model": mname, **m})
        transfer_oof[mname] = (p, u)
        print(f"  {mname:34s} | MacroF1={m['Macro_F1']:.3f} AnyCompAUC={m['AnyComp_AUC']:.3f} Rec(LnFwr={m['Rec_LnFwr']:.2f}, ShElev={m['Rec_ShElev']:.2f}, TrRot={m['Rec_TrRot']:.2f})", flush=True)

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(tables_dir / "real_trsp_benchmark_summary.csv", index=False)
    print("\n=== REAL TRSP Full Benchmark Summary (Saved) ===", flush=True)
    print(res_df.to_string(index=False), flush=True)

    # Plots: Confusion Matrix (Subject-Disjoint CV + Zero-Shot Stroke) & Calibration/DCA
    ours_p_cv, _ = clean_oof["Dual-Stream Biomech-STGCN (Ours)"]
    plot_confusion_matrix(
        ds.y,
        np.argmax(ours_p_cv, axis=1),
        TRSP_CLASSES,
        "Real TRSP (19 Subjects, Subject-Disjoint CV): 4-Class Stroke Compensation",
        figs_dir / "real_trsp_confusion_cv.png",
    )
    ours_p_tr, _ = transfer_oof["Dual-Stream Biomech-STGCN (Ours)"]
    plot_confusion_matrix(
        ds.y[te_idx],
        np.argmax(ours_p_tr, axis=1),
        TRSP_CLASSES,
        "Real TRSP Zero-Shot Transfer (Healthy -> Real Stroke Patients P01-P09)",
        figs_dir / "real_trsp_confusion_zeroshot_stroke.png",
    )
    plot_dca_and_calibration(
        y_event=(ds.y != 0).astype(int),
        p_event=1.0 - ours_p_cv[:, 0],
        title="Real TRSP: Any-Compensation Calibration & Telerehab DCA (Subject-Disjoint)",
        out_path=figs_dir / "real_trsp_calibration_dca.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["irds", "trsp", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    if args.study in ("irds", "both"):
        run_irds_study(epochs=args.epochs, n_splits=args.n_splits)
    if args.study in ("trsp", "both"):
        run_trsp_study(epochs=args.epochs, n_splits=args.n_splits)


if __name__ == "__main__":
    main()
