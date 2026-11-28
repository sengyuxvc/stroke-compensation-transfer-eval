"""End-to-end leakage-controlled rehabilitation benchmark, ablation, and clinical triage runner.

Usage examples:
    python3 scripts/run_experiment.py --dataset synthetic_kimore --n-splits 5
    python3 scripts/run_experiment.py --dataset synthetic_irds --n-splits 5
    python3 scripts/run_experiment.py --dataset irds --data-dir data/raw/irds
    python3 scripts/run_experiment.py --dataset ui_prmd --data-dir data/raw/ui_prmd
    python3 scripts/run_experiment.py --dataset kimore --data-dir data/raw/kimore
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import argparse
from pathlib import Path
import sys
import torch
import numpy as np
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.loaders import (
    RehabDataset,
    generate_synthetic_rehab_dataset,
    load_irds,
    load_kimore,
    load_ui_prmd,
)
from src.datasets.preprocess import assert_zero_subject_leakage, get_cv_splits
from src.evaluation.clinical_triage import (
    evaluate_classification,
    evaluate_regression,
    evaluate_three_zone_triage,
    plot_bland_altman,
    plot_dca_and_calibration,
)
from src.features.biomechanics import extract_biomechanical_features, generate_compensation_report
from src.models.baselines import build_classical_baselines, predict_with_uncertainty
from src.models.dual_stream import fit_and_predict_dual_stream


def load_selected_dataset(name: str, data_dir: Path | None) -> RehabDataset:
    if name == "synthetic_kimore":
        return generate_synthetic_rehab_dataset(mode="kimore", n_subjects=50, reps_per_subject=5)
    if name == "synthetic_irds":
        return generate_synthetic_rehab_dataset(mode="irds", n_subjects=40, reps_per_subject=6)
    if name == "irds":
        return load_irds(data_dir or PROJECT_ROOT / "data/raw/irds")
    if name == "ui_prmd":
        return load_ui_prmd(data_dir or PROJECT_ROOT / "data/raw/ui_prmd")
    if name == "kimore":
        return load_kimore(data_dir or PROJECT_ROOT / "data/raw/kimore")
    raise ValueError(f"Unsupported dataset: {name}")


def run_benchmark(
    ds: RehabDataset,
    protocol: str = "group_kfold",
    n_splits: int = 5,
    epochs: int = 30,
) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Running [{ds.name}] | Task={ds.task} | Protocol={protocol} | N={len(ds.y)}, Subjects={len(np.unique(ds.subjects))} ===")
    bundle = extract_biomechanical_features(ds.sequences)
    splits = get_cv_splits(
        n_samples=len(ds.y),
        y=ds.y,
        groups=ds.subjects,
        task=ds.task,
        protocol=protocol,
        n_splits=n_splits,
    )
    if protocol != "leaked_random":
        assert_zero_subject_leakage(splits, ds.subjects)

    results = []
    oof_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Classical Biomechanics Baselines
    for model_name, pipe in build_classical_baselines(task=ds.task).items():
        oof_pred = np.zeros(len(ds.y), dtype=np.float32)
        oof_unc = np.zeros(len(ds.y), dtype=np.float32)
        for tr, te in splits:
            pipe.fit(bundle.f_all[tr], ds.y[tr])
            p, u = predict_with_uncertainty(pipe, bundle.f_all[te], task=ds.task)
            oof_pred[te] = p
            oof_unc[te] = u
        metrics = (
            evaluate_regression(ds.y, oof_pred, oof_unc)
            if ds.task == "regression"
            else evaluate_classification(ds.y, oof_pred)
        )
        triage = evaluate_three_zone_triage(ds.y, oof_pred, oof_unc, task=ds.task)
        results.append({"Dataset": ds.name, "Protocol": protocol, "Model": model_name, **metrics, **triage})
        oof_store[model_name] = (oof_pred, oof_unc)

    # 2. Deep Learning Ablation: Skeleton-Only ST-GCN vs Dual-Stream Biomechanics-Disentangled ST-GCN
    has_sub = ("c_PO" in ds.meta.columns) and ("c_CF" in ds.meta.columns)
    c_po_arr = ds.meta["c_PO"].values.astype(np.float32) if has_sub else None
    c_cf_arr = ds.meta["c_CF"].values.astype(np.float32) if has_sub else None

    for model_name, use_bio in [
        ("ST-GCN (Skeleton Only)", False),
        ("Dual-Stream Biomech-STGCN (Ours)", True),
    ]:
        oof_pred = np.zeros(len(ds.y), dtype=np.float32)
        oof_unc = np.zeros(len(ds.y), dtype=np.float32)
        for fold_idx, (tr, te) in enumerate(splits):
            p, u, _ = fit_and_predict_dual_stream(
                seq_tr=ds.sequences[tr],
                po_tr=bundle.f_po[tr],
                cf_tr=bundle.f_cf[tr],
                y_tr=ds.y[tr],
                seq_te=ds.sequences[te],
                po_te=bundle.f_po[te],
                cf_te=bundle.f_cf[te],
                task=ds.task,
                use_biomech=use_bio,
                c_po_tr=c_po_arr[tr] if c_po_arr is not None else None,
                c_cf_tr=c_cf_arr[tr] if c_cf_arr is not None else None,
                epochs=epochs,
                seed=42 + fold_idx,
            )
            oof_pred[te] = p
            oof_unc[te] = u

        metrics = (
            evaluate_regression(ds.y, oof_pred, oof_unc)
            if ds.task == "regression"
            else evaluate_classification(ds.y, oof_pred)
        )
        triage = evaluate_three_zone_triage(ds.y, oof_pred, oof_unc, task=ds.task)
        results.append({"Dataset": ds.name, "Protocol": protocol, "Model": model_name, **metrics, **triage})
        oof_store[model_name] = (oof_pred, oof_unc)

    return pd.DataFrame(results), {"oof": oof_store, "bundle": bundle}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 3 rehabilitation assessment benchmark.")
    parser.add_argument(
        "--dataset",
        default="synthetic_kimore",
        choices=["synthetic_kimore", "synthetic_irds", "kimore", "irds", "ui_prmd"],
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--run-leakage-audit", action="store_true", help="Also run leaked random CV for Table 3 comparison.")
    args = parser.parse_args()

    ds = load_selected_dataset(args.dataset, args.data_dir)
    df_clean, artifacts = run_benchmark(ds, protocol="group_kfold", n_splits=args.n_splits, epochs=args.epochs)

    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = [df_clean]
    if args.run_leakage_audit:
        df_leaked, _ = run_benchmark(ds, protocol="leaked_random", n_splits=args.n_splits, epochs=args.epochs)
        all_dfs.append(df_leaked)

    summary_df = pd.concat(all_dfs, ignore_index=True)
    out_csv = tables_dir / f"{args.dataset}_benchmark_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\n[Saved Table] {out_csv}")
    print(summary_df.to_string(index=False))

    # Generate diagnostic figures for Ours (Dual-Stream Biomech-STGCN)
    ours_pred, ours_unc = artifacts["oof"]["Dual-Stream Biomech-STGCN (Ours)"]
    if ds.task == "regression":
        ba_path = figs_dir / f"{args.dataset}_bland_altman.png"
        plot_bland_altman(ds.y, ours_pred, f"{ds.name}: Dual-Stream Agreement (Subject-Disjoint)", ba_path)
        print(f"[Saved Figure] {ba_path}")
    else:
        dca_path = figs_dir / f"{args.dataset}_calibration_dca.png"
        plot_dca_and_calibration(
            y_event=(ds.y == 0).astype(int),
            p_event=1.0 - ours_pred,
            title=f"{ds.name}: Calibration & Decision Curve Analysis (Subject-Disjoint)",
            out_path=dca_path,
        )
        print(f"[Saved Figure] {dca_path}")

    # Clinical subgroup fairness audit (patient vs healthy)
    if "cohort" in ds.meta.columns and ds.meta["cohort"].nunique() >= 2:
        sub_rows = []
        for grp, grp_df in ds.meta.groupby("cohort"):
            idx = grp_df.index.values
            m = (
                evaluate_regression(ds.y[idx], ours_pred[idx], ours_unc[idx])
                if ds.task == "regression"
                else evaluate_classification(ds.y[idx], ours_pred[idx])
            )
            sub_rows.append({"Cohort": grp, "N": len(idx), **m})
        sub_df = pd.DataFrame(sub_rows)
        sub_csv = tables_dir / f"{args.dataset}_subgroup_audit.csv"
        sub_df.to_csv(sub_csv, index=False)
        print(f"\n[Subgroup Fairness Audit] {sub_csv}")
        print(sub_df.to_string(index=False))

    # Demonstrate therapist-interpretable compensation diagnostic on the worst-scoring patient case
    bundle = artifacts["bundle"]
    healthy_mask = (ds.meta["cohort"] == "healthy").values if "cohort" in ds.meta.columns else (ds.y == np.max(ds.y))
    if not np.any(healthy_mask):
        healthy_mask = np.ones(len(ds.y), dtype=bool)
    ref_mu = bundle.f_cf[healthy_mask].mean(axis=0)
    ref_sd = bundle.f_cf[healthy_mask].std(axis=0)
    worst_idx = int(np.argmin(ours_pred))
    report = generate_compensation_report(ds.sequences[worst_idx], ref_mu, ref_sd)
    print(f"\n[Sample Clinical Compensation Report | Subject={ds.subjects[worst_idx]}, Exercise={ds.exercises[worst_idx]}]")
    for item in report["top_findings"]:
        print(
            f"  - {item['label']}: z={item['z_score']:+.2f}, peak={item['peak_value']} @ {item['peak_frame_pct']}% cycle | {item['corrective_cue']}"
        )


if __name__ == "__main__":
    main()
