"""Locked TRSP Primary Endpoint, Patient-Only LOSO, Baseline Ablation, and Leakage Audit.

Strictly implements ANALYSIS_PLAN.md:
- Verified TRSP label map: 0=NoComp(1), 1=ShElev(2), 2=TrRot(3), 3=LnFwr(4).
- All clinical metrics computed STRICTLY on the 9 real post-stroke patients (P01-P09, 20,935 frames).
- Primary Endpoint: Zero-shot transfer (train/tune thresholds ONLY on healthy H01-H10 -> test on P01-P09).
- Secondary Analysis 1: Patient-only 9-fold LOSO (pool all 9 folds before computing global metrics + per-patient table).
- Secondary Analysis 2: Leakage Audit on patients (random frame split vs patient-only LOSO).
- Main Protagonist: Single interpretable biomechanical indicators + Causal Initial-Segment Baseline (first 30 frames = 1.0s).
- Comparators: RF, GBDT, MLP (causal biomechanical features), Skeleton-only ST-GCN, Dual-Stream Biomech-STGCN.
- Statistical Inference: Subject-clustered Bootstrap 95% CI (B=1,000, resampling subjects, NEVER frames).
- Exports locked thresholds & healthy z-score parameters to outputs/tables/locked_trsp_params.json.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import argparse
import json
from pathlib import Path
import sys
import time
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.loaders import TRSP_LABEL_NAMES, TRSPSequence, load_trsp_sequences
from src.evaluation.event_metrics import (
    apply_causal_debounce,
    evaluate_frame_and_event_pooled,
    extract_contiguous_runs,
    paired_subject_bootstrap_delta,
    per_patient_table,
    subject_bootstrap_ci,
    tune_threshold_on_healthy,
)
from src.features.causal_biomechanics import build_causal_frame_feature_matrix, compute_causal_indicators
from src.models.baselines import build_classical_baselines
from src.models.dual_stream import fit_and_predict_dual_stream

CLASS_SPEC = [
    (1, "ShElev", "shelev"),
    (2, "TrRot", "trrot"),
    (3, "LnFwr", "lnfwr"),
    (-1, "AnyComp", "anycomp"),
]


def _fmt_ci(triplet: tuple[float, float, float]) -> str:
    pt, lo, hi = triplet
    if not np.isfinite(pt):
        return "NA"
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{pt:.3f} ({lo:.3f}–{hi:.3f})"
    return f"{pt:.3f}"


def _prepare_trsp_frame_data(
    seqs: list[TRSPSequence], baseline_frames: int = 30
) -> dict:
    """Precompute causal raw & baseline-calibrated single indicators and ML features per sequence."""
    ind_list, f_raw_list, f_cal_list = [], [], []
    for s in seqs:
        ind = compute_causal_indicators(s.coords, baseline_frames=baseline_frames)
        ind_list.append(ind)
        f_raw_list.append(build_causal_frame_feature_matrix(s.coords, baseline_frames=baseline_frames, calibrated=False))
        f_cal_list.append(build_causal_frame_feature_matrix(s.coords, baseline_frames=baseline_frames, calibrated=True))
    return {"ind": ind_list, "f_raw": f_raw_list, "f_cal": f_cal_list}


def _compute_anycomp_composite(
    ind_list: list[dict],
    healthy_idx: list[int],
    calibrated: bool,
) -> tuple[list[np.ndarray], dict]:
    """Composite AnyComp score = max standardized z-score across (ShElev, TrRot, LnFwr).
    Mean & std are fit STRICTLY on healthy NoComp frames (zero patient leakage)."""
    sfx = "cal" if calibrated else "raw"
    keys = [f"shelev_{sfx}", f"trrot_{sfx}", f"lnfwr_{sfx}"]
    stats = {}
    for k in keys:
        vals = np.concatenate([ind_list[i][k] for i in healthy_idx])
        stats[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals) + 1e-6)}

    scores = []
    for ind in ind_list:
        zs = [(ind[k] - stats[k]["mean"]) / stats[k]["std"] for k in keys]
        scores.append(np.maximum.reduce(zs).astype(np.float32))
    return scores, stats


def _extract_causal_skeleton_clips(
    seqs: list[TRSPSequence],
    feat_list: list[np.ndarray],
    step: int = 3,
    clip_len: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal backward-looking clips [t - clip_len + 1, t] at stride `step` for DL comparators.
    Returns (clips_seq, po_proxy, cf_feats, labels, seq_frame_refs)."""
    clips, cf_rows, ys = [], [], []
    seq_ids, frame_ids = [], []
    for si, s in enumerate(seqs):
        nf = len(s.labels)
        coords = s.coords[:, :21, :].copy()
        # Causal root-centering on SpineBase (0) per frame (already shoulder-width scaled isotropically)
        coords = coords - coords[:, 0:1, :]
        feats = feat_list[si]
        for t in range(0, nf, step):
            start = t - clip_len + 1
            if start >= 0:
                clip = coords[start : t + 1]
            else:
                pad = np.repeat(coords[0:1], -start, axis=0)
                clip = np.concatenate([pad, coords[0 : t + 1]], axis=0)
            clips.append(clip)
            cf_rows.append(feats[t])
            ys.append(int(s.labels[t]))
            seq_ids.append(si)
            frame_ids.append(t)
    clips_arr = np.stack(clips, axis=0).astype(np.float32)
    cf_arr = np.stack(cf_rows, axis=0).astype(np.float32)
    return clips_arr, cf_arr[:, :8], cf_arr, np.asarray(ys, dtype=np.int64), np.column_stack([seq_ids, frame_ids])


def _interpolate_strided_probs(
    probs_strided: np.ndarray,
    refs: np.ndarray,
    target_seq_indices: list[int],
    seqs: list[TRSPSequence],
) -> dict[int, np.ndarray]:
    """Causal zero-order-hold (forward-fill) from strided predictions back to full 30 Hz frame resolution."""
    out: dict[int, np.ndarray] = {}
    for si in target_seq_indices:
        nf = len(seqs[si].labels)
        mask = refs[:, 0] == si
        f_idx = refs[mask, 1]
        p_sub = probs_strided[mask]
        full_p = np.zeros((nf, p_sub.shape[1]), dtype=np.float32)
        for k in range(len(f_idx)):
            st = int(f_idx[k])
            ed = int(f_idx[k + 1]) if k + 1 < len(f_idx) else nf
            full_p[st:ed] = p_sub[k]
        out[si] = full_p
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-frames", type=int, default=30, help="Causal initial baseline frames (30 = 1.0s)")
    parser.add_argument("--min-event-frames", type=int, default=10, help="Min ground-truth event duration (10 = 0.33s)")
    parser.add_argument("--min-alarm-frames", type=int, default=5, help="Causal alarm debounce frames (5 = 0.17s)")
    parser.add_argument("--dl-epochs", type=int, default=12)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    seqs = load_trsp_sequences(PROJECT_ROOT / "data/raw/trsp")
    h_idx = [i for i, s in enumerate(seqs) if s.cohort == "healthy"]
    p_idx = [i for i, s in enumerate(seqs) if s.cohort == "stroke_patient"]
    print(f"[TRSP] Loaded {len(seqs)} unique sequences (Healthy={len(h_idx)}, Patients={len(p_idx)}) in {time.time()-t0:.1f}s", flush=True)

    prep = _prepare_trsp_frame_data(seqs, baseline_frames=args.baseline_frames)
    any_raw, stats_raw = _compute_anycomp_composite(prep["ind"], h_idx, calibrated=False)
    any_cal, stats_cal = _compute_anycomp_composite(prep["ind"], h_idx, calibrated=True)

    # =========================================================================
    # PRIMARY ENDPOINT: Zero-Shot Healthy (H01-H10) -> Real Stroke Patients (P01-P09)
    # =========================================================================
    print("\n=== PRIMARY ENDPOINT: Zero-Shot Transfer (Healthy H01-H10 -> Real Stroke Patients P01-P09) ===", flush=True)
    primary_rows = []
    locked_thresholds: dict[str, float] = {}
    indicator_patient_recs: dict[str, dict[str, list[dict]]] = {"raw": {}, "cal": {}}

    # 1. Main Protagonist: Single Interpretable Biomechanical Indicators (Raw vs Causal Baseline-Calibrated)
    for mode, label_mode in [("raw", "Biomech-Single (Uncalibrated)"), ("cal", "Biomech-Single (Causal-30f Calibrated)")]:
        for cls_id, cname, key_prefix in CLASS_SPEC:
            if cls_id == -1:
                h_scores = np.concatenate([any_cal[i] if mode == "cal" else any_raw[i] for i in h_idx])
                p_recs = [
                    {
                        "subject": seqs[i].subject,
                        "condition": seqs[i].condition,
                        "y_true": seqs[i].labels,
                        "score": any_cal[i] if mode == "cal" else any_raw[i],
                    }
                    for i in p_idx
                ]
            else:
                k = f"{key_prefix}_{mode}"
                h_scores = np.concatenate([prep["ind"][i][k] for i in h_idx])
                p_recs = [
                    {
                        "subject": seqs[i].subject,
                        "condition": seqs[i].condition,
                        "y_true": seqs[i].labels,
                        "score": prep["ind"][i][k],
                    }
                    for i in p_idx
                ]

            h_y = np.concatenate([seqs[i].labels for i in h_idx])
            h_subj = np.concatenate([np.full(len(seqs[i].labels), seqs[i].subject) for i in h_idx])
            h_y_bin = (h_y > 0).astype(int) if cls_id == -1 else (h_y == cls_id).astype(int)
            th = tune_threshold_on_healthy(h_y_bin, h_scores, h_subj)
            locked_thresholds[f"{cname}_{mode}"] = th
            indicator_patient_recs[mode][cname] = p_recs

            ci_10 = subject_bootstrap_ci(
                p_recs, cls_id, th, min_event_frames=args.min_event_frames, min_alarm_frames=args.min_alarm_frames, n_boot=args.n_boot
            )
            ev_15 = evaluate_frame_and_event_pooled(
                p_recs, cls_id, th, min_event_frames=15, min_alarm_frames=args.min_alarm_frames
            )
            primary_rows.append(
                {
                    "Method": label_mode,
                    "Class": cname,
                    "Healthy_Threshold": round(th, 3),
                    "Frame_AUC": round(ci_10["Frame_AUC"][0], 3),
                    "Frame_AUC_95CI": _fmt_ci(ci_10["Frame_AUC"]),
                    "Frame_F1_95CI": _fmt_ci(ci_10["Frame_F1"]),
                    "Events_10f": int(ci_10["Events_N"][0]),
                    "Event_DetRate_10f_95CI": _fmt_ci(ci_10["Event_DetRate"]),
                    "Event_DetRate_15f": round(ev_15["Event_DetRate"], 3) if np.isfinite(ev_15["Event_DetRate"]) else np.nan,
                    "FA_per_min_95CI": _fmt_ci(ci_10["FA_per_min"]),
                    "Med_Latency_s": round(ci_10["Median_Latency_s"][0], 2) if np.isfinite(ci_10["Median_Latency_s"][0]) else np.nan,
                }
            )
            print(
                f"  {label_mode:39s} | {cname:7s} | AUC={_fmt_ci(ci_10['Frame_AUC']):21s} | EvDet={_fmt_ci(ci_10['Event_DetRate']):21s} | FA/m={_fmt_ci(ci_10['FA_per_min'])}",
                flush=True,
            )

            # Save per-patient table for calibrated primary indicators
            if mode == "cal":
                pt_df = per_patient_table(
                    p_recs, cls_id, th, min_event_frames=args.min_event_frames, min_alarm_frames=args.min_alarm_frames
                )
                pt_df.to_csv(tables_dir / f"trsp_zeroshot_per_patient_{cname}.csv", index=False)

    # Paired Subject-Bootstrap Delta: Calibrated minus Uncalibrated
    delta_rows = []
    print("\n--- Paired Subject-Bootstrap Delta (Causal Baseline-Calibrated minus Uncalibrated) ---", flush=True)
    for cls_id, cname, _ in CLASS_SPEC:
        d = paired_subject_bootstrap_delta(
            indicator_patient_recs["raw"][cname],
            indicator_patient_recs["cal"][cname],
            cls_id,
            locked_thresholds[f"{cname}_raw"],
            locked_thresholds[f"{cname}_cal"],
            min_event_frames=args.min_event_frames,
            min_alarm_frames=args.min_alarm_frames,
            n_boot=args.n_boot,
        )
        delta_rows.append(
            {
                "Class": cname,
                "Delta_Frame_AUC_95CI": _fmt_ci(d["Frame_AUC"]),
                "Delta_Event_DetRate_95CI": _fmt_ci(d["Event_DetRate"]),
                "Delta_FA_per_min_95CI": _fmt_ci(d["FA_per_min"]),
            }
        )
        print(
            f"  {cname:7s} | ΔAUC={_fmt_ci(d['Frame_AUC']):22s} | ΔEvDet={_fmt_ci(d['Event_DetRate']):22s} | ΔFA/m={_fmt_ci(d['FA_per_min'])}",
            flush=True,
        )
    pd.DataFrame(delta_rows).to_csv(tables_dir / "trsp_baseline_calibration_paired_delta.csv", index=False)

    # 2. ML Comparators (RF, GBDT, MLP) on Causal Baseline-Calibrated Biomechanical Features (Trained ONLY on Healthy)
    print("\n--- Zero-Shot ML Comparators (Trained Strictly on Healthy H01-H10 -> Tested on Patients P01-P09) ---", flush=True)
    X_h = np.vstack([prep["f_cal"][i][::3] for i in h_idx])  # stride 3 (10 Hz) for fast training without changing temporal coverage
    y_h = np.concatenate([seqs[i].labels[::3] for i in h_idx])
    h_subj_sub = np.concatenate([np.full(len(seqs[i].labels[::3]), seqs[i].subject) for i in h_idx])

    for mname, pipe in build_classical_baselines("multiclass").items():
        pipe.fit(X_h, y_h)
        h_probs = pipe.predict_proba(X_h)
        p_probs_map = {i: pipe.predict_proba(prep["f_cal"][i]) for i in p_idx}
        for cls_id, cname, _ in CLASS_SPEC:
            h_sc = (1.0 - h_probs[:, 0]) if cls_id == -1 else h_probs[:, cls_id]
            h_yb = (y_h > 0).astype(int) if cls_id == -1 else (y_h == cls_id).astype(int)
            th = tune_threshold_on_healthy(h_yb, h_sc, h_subj_sub)
            p_recs = [
                {
                    "subject": seqs[i].subject,
                    "y_true": seqs[i].labels,
                    "score": (1.0 - p_probs_map[i][:, 0]) if cls_id == -1 else p_probs_map[i][:, cls_id],
                }
                for i in p_idx
            ]
            ci_10 = subject_bootstrap_ci(
                p_recs, cls_id, th, min_event_frames=args.min_event_frames, min_alarm_frames=args.min_alarm_frames, n_boot=args.n_boot
            )
            ev_15 = evaluate_frame_and_event_pooled(
                p_recs, cls_id, th, min_event_frames=15, min_alarm_frames=args.min_alarm_frames
            )
            primary_rows.append(
                {
                    "Method": f"{mname} (Causal-Cal)",
                    "Class": cname,
                    "Healthy_Threshold": round(th, 3),
                    "Frame_AUC": round(ci_10["Frame_AUC"][0], 3),
                    "Frame_AUC_95CI": _fmt_ci(ci_10["Frame_AUC"]),
                    "Frame_F1_95CI": _fmt_ci(ci_10["Frame_F1"]),
                    "Events_10f": int(ci_10["Events_N"][0]),
                    "Event_DetRate_10f_95CI": _fmt_ci(ci_10["Event_DetRate"]),
                    "Event_DetRate_15f": round(ev_15["Event_DetRate"], 3) if np.isfinite(ev_15["Event_DetRate"]) else np.nan,
                    "FA_per_min_95CI": _fmt_ci(ci_10["FA_per_min"]),
                    "Med_Latency_s": round(ci_10["Median_Latency_s"][0], 2) if np.isfinite(ci_10["Median_Latency_s"][0]) else np.nan,
                }
            )
            print(
                f"  {mname + ' (Causal-Cal)':39s} | {cname:7s} | AUC={_fmt_ci(ci_10['Frame_AUC']):21s} | EvDet={_fmt_ci(ci_10['Event_DetRate']):21s} | FA/m={_fmt_ci(ci_10['FA_per_min'])}",
                flush=True,
            )

    # 3. DL Comparators (Pure ST-GCN vs Dual-Stream) on Strictly Causal 15-Frame Clips (stride 5 = 6 Hz -> 30 Hz ZOH)
    print("\n--- Zero-Shot DL Comparators (Causal 0.5s Clips, Trained ONLY on Healthy H01-H10) ---", flush=True)
    clips_all, po_all, cf_all, y_all_clip, refs_all = _extract_causal_skeleton_clips(seqs, prep["f_cal"], step=5, clip_len=15)
    h_mask = np.isin(refs_all[:, 0], h_idx)
    p_mask = np.isin(refs_all[:, 0], p_idx)

    for mname, use_bio in [
        ("ST-GCN (Skeleton Only)", False),
        ("Dual-Stream Biomech-STGCN", True),
    ]:
        # Evaluate on both healthy (for threshold tuning) and patients (zero-shot)
        p_tr_te, _, _ = fit_and_predict_dual_stream(
            clips_all[h_mask], po_all[h_mask], cf_all[h_mask], y_all_clip[h_mask],
            clips_all, po_all, cf_all,
            task="multiclass", num_classes=4, use_biomech=use_bio,
            epochs=args.dl_epochs, batch_size=256, mc_samples=6, seed=42,
        )
        h_probs = p_tr_te[h_mask]
        h_y_c = y_all_clip[h_mask]
        h_subj_c = np.array([seqs[int(si)].subject for si in refs_all[h_mask, 0]])
        p_probs_map = _interpolate_strided_probs(p_tr_te[p_mask], refs_all[p_mask], p_idx, seqs)

        for cls_id, cname, _ in CLASS_SPEC:
            h_sc = (1.0 - h_probs[:, 0]) if cls_id == -1 else h_probs[:, cls_id]
            h_yb = (h_y_c > 0).astype(int) if cls_id == -1 else (h_y_c == cls_id).astype(int)
            th = tune_threshold_on_healthy(h_yb, h_sc, h_subj_c)
            p_recs = [
                {
                    "subject": seqs[i].subject,
                    "y_true": seqs[i].labels,
                    "score": (1.0 - p_probs_map[i][:, 0]) if cls_id == -1 else p_probs_map[i][:, cls_id],
                }
                for i in p_idx
            ]
            ci_10 = subject_bootstrap_ci(
                p_recs, cls_id, th, min_event_frames=args.min_event_frames, min_alarm_frames=args.min_alarm_frames, n_boot=args.n_boot
            )
            ev_15 = evaluate_frame_and_event_pooled(
                p_recs, cls_id, th, min_event_frames=15, min_alarm_frames=args.min_alarm_frames
            )
            primary_rows.append(
                {
                    "Method": mname,
                    "Class": cname,
                    "Healthy_Threshold": round(th, 3),
                    "Frame_AUC": round(ci_10["Frame_AUC"][0], 3),
                    "Frame_AUC_95CI": _fmt_ci(ci_10["Frame_AUC"]),
                    "Frame_F1_95CI": _fmt_ci(ci_10["Frame_F1"]),
                    "Events_10f": int(ci_10["Events_N"][0]),
                    "Event_DetRate_10f_95CI": _fmt_ci(ci_10["Event_DetRate"]),
                    "Event_DetRate_15f": round(ev_15["Event_DetRate"], 3) if np.isfinite(ev_15["Event_DetRate"]) else np.nan,
                    "FA_per_min_95CI": _fmt_ci(ci_10["FA_per_min"]),
                    "Med_Latency_s": round(ci_10["Median_Latency_s"][0], 2) if np.isfinite(ci_10["Median_Latency_s"][0]) else np.nan,
                }
            )
            print(
                f"  {mname:39s} | {cname:7s} | AUC={_fmt_ci(ci_10['Frame_AUC']):21s} | EvDet={_fmt_ci(ci_10['Event_DetRate']):21s} | FA/m={_fmt_ci(ci_10['FA_per_min'])}",
                flush=True,
            )

    primary_df = pd.DataFrame(primary_rows)
    primary_df.to_csv(tables_dir / "trsp_primary_zeroshot_patients.csv", index=False)

    # =========================================================================
    # SECONDARY ANALYSIS 1: Patient-Only 9-Fold LOSO (Pool All 9 Folds First!)
    # SECONDARY ANALYSIS 2: Patient Leakage Audit (Random Frame Split vs LOSO)
    # =========================================================================
    print("\n=== SECONDARY ANALYSES: TRSP Patient-Only 9-Fold LOSO vs Random-Frame Leakage Audit ===", flush=True)
    patient_ids = sorted(set(seqs[i].subject for i in p_idx))
    sec_rows = []

    for mname, pipe_template in build_classical_baselines("multiclass").items():
        # --- 1. Strict 9-fold Patient-Only LOSO ---
        oof_probs: dict[int, np.ndarray] = {}
        oof_ths: dict[int, list[float]] = {c: [] for c, _, _ in CLASS_SPEC}
        for held_pid in patient_ids:
            tr_seqs = [i for i in p_idx if seqs[i].subject != held_pid]
            te_seqs = [i for i in p_idx if seqs[i].subject == held_pid]
            X_tr = np.vstack([prep["f_cal"][i][::3] for i in tr_seqs])
            y_tr = np.concatenate([seqs[i].labels[::3] for i in tr_seqs])
            pipe = build_classical_baselines("multiclass")[mname]
            pipe.fit(X_tr, y_tr)
            tr_pr = pipe.predict_proba(X_tr)
            tr_sub = np.concatenate([np.full(len(seqs[i].labels[::3]), seqs[i].subject) for i in tr_seqs])
            for cls_id, _, _ in CLASS_SPEC:
                sc = (1.0 - tr_pr[:, 0]) if cls_id == -1 else tr_pr[:, cls_id]
                yb = (y_tr > 0).astype(int) if cls_id == -1 else (y_tr == cls_id).astype(int)
                oof_ths[cls_id].append(tune_threshold_on_healthy(yb, sc, tr_sub))
            for i in te_seqs:
                oof_probs[i] = pipe.predict_proba(prep["f_cal"][i])

        # Pool all 9 folds' predictions BEFORE computing global metrics
        for cls_id, cname, _ in CLASS_SPEC:
            th_med = float(np.median(oof_ths[cls_id]))
            p_recs = [
                {
                    "subject": seqs[i].subject,
                    "y_true": seqs[i].labels,
                    "score": (1.0 - oof_probs[i][:, 0]) if cls_id == -1 else oof_probs[i][:, cls_id],
                }
                for i in p_idx
            ]
            ci_10 = subject_bootstrap_ci(
                p_recs, cls_id, th_med, min_event_frames=args.min_event_frames, min_alarm_frames=args.min_alarm_frames, n_boot=args.n_boot
            )
            sec_rows.append(
                {
                    "Analysis": "Patient_LOSO_9Fold",
                    "Method": mname,
                    "Class": cname,
                    "Frame_AUC": round(ci_10["Frame_AUC"][0], 3),
                    "Frame_AUC_95CI": _fmt_ci(ci_10["Frame_AUC"]),
                    "Event_DetRate_95CI": _fmt_ci(ci_10["Event_DetRate"]),
                    "FA_per_min_95CI": _fmt_ci(ci_10["FA_per_min"]),
                }
            )
            if mname == "RF (Biomech)":
                pt_loso = per_patient_table(
                    p_recs, cls_id, th_med, min_event_frames=args.min_event_frames, min_alarm_frames=args.min_alarm_frames
                )
                pt_loso.to_csv(tables_dir / f"trsp_patient_loso_per_patient_RF_{cname}.csv", index=False)

        # --- 2. Leaked Random Frame Split on Patients (5-fold StratifiedKFold over frames) ---
        X_all_p = np.vstack([prep["f_cal"][i] for i in p_idx])
        y_all_p = np.concatenate([seqs[i].labels for i in p_idx])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        leaked_p = np.zeros((len(y_all_p), 4), dtype=np.float32)
        for tr_f, te_f in skf.split(X_all_p, y_all_p):
            pipe = build_classical_baselines("multiclass")[mname]
            # subsample train by 3 for speed (still leaked across same patients/trials!)
            pipe.fit(X_all_p[tr_f[::3]], y_all_p[tr_f[::3]])
            leaked_p[te_f] = pipe.predict_proba(X_all_p[te_f])

        # Slice back into per-sequence dicts to compute identical metrics
        offset = 0
        leaked_map = {}
        for i in p_idx:
            nf = len(seqs[i].labels)
            leaked_map[i] = leaked_p[offset : offset + nf]
            offset += nf

        for cls_id, cname, _ in CLASS_SPEC:
            p_recs = [
                {
                    "subject": seqs[i].subject,
                    "y_true": seqs[i].labels,
                    "score": (1.0 - leaked_map[i][:, 0]) if cls_id == -1 else leaked_map[i][:, cls_id],
                }
                for i in p_idx
            ]
            th_lk = 0.5
            m_lk = evaluate_frame_and_event_pooled(
                p_recs, cls_id, th_lk, min_event_frames=args.min_event_frames, min_alarm_frames=args.min_alarm_frames
            )
            sec_rows.append(
                {
                    "Analysis": "Patient_Leaked_RandomFrame",
                    "Method": mname,
                    "Class": cname,
                    "Frame_AUC": round(m_lk["Frame_AUC"], 3),
                    "Frame_AUC_95CI": f"{m_lk['Frame_AUC']:.3f} (leaked)",
                    "Event_DetRate_95CI": f"{m_lk['Event_DetRate']:.3f} (leaked)",
                    "FA_per_min_95CI": f"{m_lk['FA_per_min']:.3f} (leaked)",
                }
            )
        print(f"  Completed Patient LOSO + Leaked Audit for {mname}", flush=True)

    sec_df = pd.DataFrame(sec_rows)
    sec_df.to_csv(tables_dir / "trsp_secondary_loso_and_leakage.csv", index=False)

    # Save locked parameters JSON for one-shot external validation (IRDS & NTU)
    locked_payload = {
        "baseline_frames": args.baseline_frames,
        "min_event_frames": args.min_event_frames,
        "min_alarm_frames": args.min_alarm_frames,
        "label_map": {"1": "NoComp", "2": "ShElev", "3": "TrRot", "4": "LnFwr"},
        "healthy_thresholds": locked_thresholds,
        "healthy_zscore_stats_cal": stats_cal,
        "healthy_zscore_stats_raw": stats_raw,
    }
    with open(tables_dir / "locked_trsp_params.json", "w") as f:
        json.dump(locked_payload, f, indent=2)

    # =========================================================================
    # GENERATE REVISED ADVISOR-APPROVED FIGURES (NO DCA, NO CLIPPED TITLES)
    # =========================================================================
    # Fig 1: Zero-shot Patient AUC Comparison across Classes (Uncalibrated vs Causal Baseline-Calibrated vs Comparators)
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=220)
    methods_plot = [
        "Biomech-Single (Uncalibrated)",
        "Biomech-Single (Causal-30f Calibrated)",
        "RF (Biomech) (Causal-Cal)",
        "MLP (Biomech) (Causal-Cal)",
        "ST-GCN (Skeleton Only)",
        "Dual-Stream Biomech-STGCN",
    ]
    short_labels = ["Single Raw", "Single Causal-Cal", "RF (Cal)", "MLP (Cal)", "ST-GCN Only", "Dual-Stream"]
    colors = ["#94A3B8", "#2563EB", "#059669", "#0D9488", "#F59E0B", "#7C3AED"]
    classes_plot = ["ShElev", "TrRot", "LnFwr", "AnyComp"]
    x = np.arange(len(classes_plot))
    width = 0.13
    for mi, (mfull, mshort, col) in enumerate(zip(methods_plot, short_labels, colors)):
        sub = primary_df[primary_df["Method"] == mfull].set_index("Class")
        vals = [float(sub.loc[c, "Frame_AUC"]) for c in classes_plot]
        ax.bar(x + (mi - 2.5) * width, vals, width=width, label=mshort, color=col, edgecolor="white", linewidth=0.5)
    ax.axhline(0.5, color="#6B7280", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Shoulder Elevation\n(ShElev, n=519f)", "Trunk Rotation\n(TrRot, n=1023f)", "Trunk Forward Lean\n(LnFwr, n=290f)", "Any Compensation\n(AnyComp, n=1832f)"])
    ax.set_ylim(0.35, 1.0)
    ax.set_ylabel("Frame-Level ROC-AUC on Real Stroke Patients (P01–P09)")
    ax.set_title("TRSP Primary Endpoint: Zero-Shot Detection on 9 Post-Stroke Patients (Trained/Tuned on Healthy Only)", fontsize=10.5)
    ax.legend(ncol=3, fontsize=8.5, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figs_dir / "fig1_trsp_zeroshot_auc_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Real Stroke Patient Case Timeline (P08 has ShElev, TrRot, and LnFwr!)
    p08_seqs = [i for i in p_idx if seqs[i].subject == "P08"]
    best_si = max(p08_seqs, key=lambda idx: int(np.sum(seqs[idx].labels > 0)))
    s_case = seqs[best_si]
    ind_case = prep["ind"][best_si]
    t_sec = np.arange(len(s_case.labels)) / 30.0

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 6.8), dpi=220, sharex=True)
    panel_specs = [
        (1, "ShElev", "shelev_cal", "Shoulder Elevation Δ (torso units)", "#2563EB"),
        (2, "TrRot", "trrot_cal", "Trunk Axial Rotation |Δ°|", "#059669"),
        (3, "LnFwr", "lnfwr_cal", "Trunk Forward Lean Δ°", "#DC2626"),
    ]
    for ax_i, (cid, cname, kcol, ylabel, col) in zip(axes, panel_specs):
        sig = ind_case[kcol]
        th = locked_thresholds[f"{cname}_cal"]
        alarm = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=args.min_alarm_frames)
        # Shade causal 1.0s baseline segment
        ax_i.axvspan(0.0, args.baseline_frames / 30.0, color="#E5E7EB", alpha=0.75, label="Causal baseline (0–1s)")
        # Shade ground-truth events
        for ev_s, ev_e in extract_contiguous_runs(s_case.labels == cid, min_len=args.min_event_frames):
            ax_i.axvspan(ev_s / 30.0, ev_e / 30.0, color=col, alpha=0.20, label=f"True {cname} event")
        ax_i.plot(t_sec, sig, color=col, linewidth=1.3, label=f"Causal-calibrated {cname}")
        ax_i.axhline(th, color="#111827", linestyle="--", linewidth=1.0, label=f"Healthy threshold ({th:.2f})")
        al_t = t_sec[alarm]
        if len(al_t) > 0:
            ax_i.scatter(al_t, np.full_like(al_t, float(np.max(sig)) * 0.95), marker="v", s=14, color="#111827", label="Causal alarm")
        ax_i.set_ylabel(ylabel, fontsize=8.5)
        ax_i.grid(alpha=0.25)
        # Deduplicate legend entries
        handles, labels = ax_i.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax_i.legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=7.5, ncol=3)
    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(f"Real Stroke Patient Case Timeline ({s_case.subject} – {s_case.condition}): Causal Indicators, True Events & Alarms", fontsize=10.5, y=0.995)
    fig.tight_layout()
    fig.savefig(figs_dir / "fig2_trsp_patient_case_timeline.png", bbox_inches="tight")
    plt.close(fig)

    print("\n[Done] All TRSP primary, LOSO, leakage audit tables and figures saved!", flush=True)


if __name__ == "__main__":
    main()
