"""TRSP v1.1 Locked Primary Endpoint, LOSO Diagnosis, Trivial Baselines, and Post-Hoc Exploratory Plots.

Implements Round-2 methodological refinements (ANALYSIS_PLAN.md v1.1):
- Separates Pre-Active Events from true Post-Onset Latency (s).
- Adds `NoComp_Alarm_Time_pct` (% of NoComp duration spent under false alarm).
- Adds `Always-Alarm` and `Never-Alarm` trivial reference baselines.
- Reports `Pos_Patients` and `Events_10f` on every row; suppresses Bootstrap CI for LnFwr (n=2 patients, descriptive only).
- Reports BOTH Pooled AUC and Median Per-Patient AUC in Patient-Only 9-Fold LOSO.
- Generates post-hoc exploratory figures:
    * fig3_posthoc_amplitude_comparison.png (Healthy scripted vs Patient spontaneous vs Patient NoComp)
    * fig4_posthoc_threshold_tradeoff.png   (Event Detection Rate vs NoComp Alarm Time % across thresholds)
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

from src.datasets.loaders import TRSPSequence, load_trsp_sequences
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


def _fmt_ci(triplet: tuple[float, float, float], suppress_ci: bool = False) -> str:
    pt, lo, hi = triplet
    if not np.isfinite(pt):
        return "NA"
    if suppress_ci:
        return f"{pt:.3f} (desc., n=2)"
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{pt:.3f} ({lo:.3f}–{hi:.3f})"
    return f"{pt:.3f}"


def _prepare_trsp_frame_data(seqs: list[TRSPSequence], baseline_frames: int = 30) -> dict:
    ind_list, f_raw_list, f_cal_list = [], [], []
    for s in seqs:
        ind = compute_causal_indicators(s.coords, baseline_frames=baseline_frames)
        ind_list.append(ind)
        f_raw_list.append(build_causal_frame_feature_matrix(s.coords, baseline_frames=baseline_frames, calibrated=False))
        f_cal_list.append(build_causal_frame_feature_matrix(s.coords, baseline_frames=baseline_frames, calibrated=True))
    return {"ind": ind_list, "f_raw": f_raw_list, "f_cal": f_cal_list}


def _compute_anycomp_composite(
    ind_list: list[dict], healthy_idx: list[int], calibrated: bool
) -> tuple[list[np.ndarray], dict]:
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
    seqs: list[TRSPSequence], feat_list: list[np.ndarray], step: int = 5, clip_len: int = 15
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    clips, cf_rows, ys, seq_ids, frame_ids = [], [], [], [], []
    for si, s in enumerate(seqs):
        nf = len(s.labels)
        coords = s.coords[:, :21, :].copy()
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
    return (
        np.stack(clips, axis=0).astype(np.float32),
        np.stack(cf_rows, axis=0)[:, :8].astype(np.float32),
        np.stack(cf_rows, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.column_stack([seq_ids, frame_ids]),
    )


def _interpolate_strided_probs(
    probs_strided: np.ndarray, refs: np.ndarray, target_seq_indices: list[int], seqs: list[TRSPSequence]
) -> dict[int, np.ndarray]:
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


def _build_primary_row(
    method: str,
    cname: str,
    th: float,
    ci_10: dict,
    ev_15: dict,
    suppress_ci: bool,
) -> dict:
    return {
        "Method": method,
        "Class": cname,
        "Pos_Patients": int(ci_10["Pos_Patients"][0]),
        "Events_10f": int(ci_10["Events_N"][0]),
        "Healthy_Threshold": round(th, 3) if np.isfinite(th) else np.nan,
        "Frame_AUC": round(ci_10["Frame_AUC"][0], 3),
        "Frame_AUC_95CI": _fmt_ci(ci_10["Frame_AUC"], suppress_ci=suppress_ci),
        "Median_Pat_AUC": round(ci_10["Median_Pat_AUC"][0], 3) if np.isfinite(ci_10["Median_Pat_AUC"][0]) else np.nan,
        "Frame_F1_95CI": _fmt_ci(ci_10["Frame_F1"], suppress_ci=suppress_ci),
        "Event_DetRate_10f_95CI": _fmt_ci(ci_10["Event_DetRate"], suppress_ci=suppress_ci),
        "Event_DetRate_15f": round(ev_15["Event_DetRate"], 3) if np.isfinite(ev_15["Event_DetRate"]) else np.nan,
        "PreActive_pct": round(ci_10["PreActive_pct"][0], 1) if np.isfinite(ci_10["PreActive_pct"][0]) else np.nan,
        "PostOnset_Latency_s": round(ci_10["PostOnset_Latency_s"][0], 2) if np.isfinite(ci_10["PostOnset_Latency_s"][0]) else np.nan,
        "FA_per_min_95CI": _fmt_ci(ci_10["FA_per_min"], suppress_ci=False),
        "NoComp_Alarm_Time_pct": round(ci_10["NoComp_Alarm_Time_pct"][0], 1),
        "NoComp_Alarm_Time_95CI": _fmt_ci(ci_10["NoComp_Alarm_Time_pct"], suppress_ci=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-frames", type=int, default=30)
    parser.add_argument("--min-event-frames", type=int, default=10)
    parser.add_argument("--min-alarm-frames", type=int, default=5)
    parser.add_argument("--dl-epochs", type=int, default=12)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    seqs = load_trsp_sequences(PROJECT_ROOT / "data/raw/trsp")
    h_idx = [i for i, s in enumerate(seqs) if s.cohort == "healthy"]
    p_idx = [i for i, s in enumerate(seqs) if s.cohort == "stroke_patient"]
    prep = _prepare_trsp_frame_data(seqs, baseline_frames=args.baseline_frames)
    any_raw, stats_raw = _compute_anycomp_composite(prep["ind"], h_idx, calibrated=False)
    any_cal, stats_cal = _compute_anycomp_composite(prep["ind"], h_idx, calibrated=True)

    primary_rows = []
    locked_thresholds: dict[str, float] = {}
    indicator_patient_recs: dict[str, dict[str, list[dict]]] = {"raw": {}, "cal": {}}

    # 0. Trivial Reference Baselines (Always-Alarm & Never-Alarm) per Section 5.3
    dummy_recs = [
        {"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": np.zeros(len(seqs[i].labels), dtype=np.float32)}
        for i in p_idx
    ]
    for triv_mode, triv_label in [("always_alarm", "Reference: Always-Alarm"), ("never_alarm", "Reference: Never-Alarm")]:
        for cls_id, cname, _ in CLASS_SPEC:
            m10 = evaluate_frame_and_event_pooled(
                dummy_recs, cls_id, 0.5, args.min_event_frames, args.min_alarm_frames, override_pred_mode=triv_mode
            )
            m15 = evaluate_frame_and_event_pooled(
                dummy_recs, cls_id, 0.5, 15, args.min_alarm_frames, override_pred_mode=triv_mode
            )
            primary_rows.append(
                {
                    "Method": triv_label,
                    "Class": cname,
                    "Pos_Patients": int(m10["Pos_Patients"]),
                    "Events_10f": int(m10["Events_N"]),
                    "Healthy_Threshold": np.nan,
                    "Frame_AUC": 0.500,
                    "Frame_AUC_95CI": "0.500 (ref)",
                    "Median_Pat_AUC": 0.500,
                    "Frame_F1_95CI": f"{m10['Frame_F1']:.3f} (ref)",
                    "Event_DetRate_10f_95CI": f"{m10['Event_DetRate']:.3f} (ref)",
                    "Event_DetRate_15f": round(m15["Event_DetRate"], 3),
                    "PreActive_pct": round(m10["PreActive_pct"], 1) if np.isfinite(m10["PreActive_pct"]) else np.nan,
                    "PostOnset_Latency_s": np.nan,
                    "FA_per_min_95CI": f"{m10['FA_per_min']:.3f} (ref)",
                    "NoComp_Alarm_Time_pct": round(m10["NoComp_Alarm_Time_pct"], 1),
                    "NoComp_Alarm_Time_95CI": f"{m10['NoComp_Alarm_Time_pct']:.1f}% (ref)",
                }
            )

    # 1. Single Interpretable Biomechanical Indicators (Uncalibrated vs Causal 30f Baseline-Calibrated)
    for mode, label_mode in [("raw", "Biomech-Single (Uncalibrated)"), ("cal", "Biomech-Single (Causal-30f Calibrated)")]:
        for cls_id, cname, key_prefix in CLASS_SPEC:
            suppress_ci = (cname == "LnFwr")  # Only 2 positive patients -> descriptive only
            if cls_id == -1:
                h_scores = np.concatenate([any_cal[i] if mode == "cal" else any_raw[i] for i in h_idx])
                p_recs = [
                    {"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": any_cal[i] if mode == "cal" else any_raw[i]}
                    for i in p_idx
                ]
            else:
                k = f"{key_prefix}_{mode}"
                h_scores = np.concatenate([prep["ind"][i][k] for i in h_idx])
                p_recs = [
                    {"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": prep["ind"][i][k]}
                    for i in p_idx
                ]

            h_y = np.concatenate([seqs[i].labels for i in h_idx])
            h_subj = np.concatenate([np.full(len(seqs[i].labels), seqs[i].subject) for i in h_idx])
            h_y_bin = (h_y > 0).astype(int) if cls_id == -1 else (h_y == cls_id).astype(int)
            th = tune_threshold_on_healthy(h_y_bin, h_scores, h_subj)
            locked_thresholds[f"{cname}_{mode}"] = th
            indicator_patient_recs[mode][cname] = p_recs

            ci_10 = subject_bootstrap_ci(p_recs, cls_id, th, args.min_event_frames, args.min_alarm_frames, n_boot=args.n_boot)
            ev_15 = evaluate_frame_and_event_pooled(p_recs, cls_id, th, 15, args.min_alarm_frames)
            row = _build_primary_row(label_mode, cname, th, ci_10, ev_15, suppress_ci=suppress_ci)
            primary_rows.append(row)
            print(
                f"  {label_mode:39s} | {cname:7s} | AUC={row['Frame_AUC_95CI']:20s} | Ev={row['Event_DetRate_10f_95CI']:20s} | PreAct={str(row['PreActive_pct']):>5s}% | PostLat={str(row['PostOnset_Latency_s']):>4s}s | NC_Time={row['NoComp_Alarm_Time_pct']:5.1f}%",
                flush=True,
            )
            if mode == "cal":
                per_patient_table(p_recs, cls_id, th, args.min_event_frames, args.min_alarm_frames).to_csv(
                    tables_dir / f"trsp_zeroshot_per_patient_{cname}.csv", index=False
                )

    # Paired Delta (Calibrated - Uncalibrated), flagging LnFwr descriptive only & ShElev exploratory
    delta_rows = []
    for cls_id, cname, _ in CLASS_SPEC:
        suppress_ci = (cname == "LnFwr")
        d = paired_subject_bootstrap_delta(
            indicator_patient_recs["raw"][cname],
            indicator_patient_recs["cal"][cname],
            cls_id,
            locked_thresholds[f"{cname}_raw"],
            locked_thresholds[f"{cname}_cal"],
            args.min_event_frames,
            args.min_alarm_frames,
            n_boot=args.n_boot,
        )
        delta_rows.append(
            {
                "Class": cname,
                "Pos_Patients": 3 if cname == "ShElev" else (5 if cname == "TrRot" else (2 if cname == "LnFwr" else 6)),
                "Note": "descriptive only (n=2)" if cname == "LnFwr" else ("exploratory (n=3)" if cname == "ShElev" else ""),
                "Delta_Frame_AUC_95CI": _fmt_ci(d["Frame_AUC"], suppress_ci=suppress_ci),
                "Delta_Event_DetRate_95CI": _fmt_ci(d["Event_DetRate"], suppress_ci=suppress_ci),
                "Delta_FA_per_min_95CI": _fmt_ci(d["FA_per_min"], suppress_ci=False),
                "Delta_NoComp_Alarm_Time_pct_95CI": _fmt_ci(d["NoComp_Alarm_Time_pct"], suppress_ci=False),
            }
        )
    pd.DataFrame(delta_rows).to_csv(tables_dir / "trsp_baseline_calibration_paired_delta.csv", index=False)

    # 2. ML Comparators (RF, GBDT, MLP) on Causal Baseline-Calibrated Features (Trained ONLY on Healthy)
    X_h = np.vstack([prep["f_cal"][i][::3] for i in h_idx])
    y_h = np.concatenate([seqs[i].labels[::3] for i in h_idx])
    h_subj_sub = np.concatenate([np.full(len(seqs[i].labels[::3]), seqs[i].subject) for i in h_idx])

    for mname, pipe in build_classical_baselines("multiclass").items():
        pipe.fit(X_h, y_h)
        h_probs = pipe.predict_proba(X_h)
        p_probs_map = {i: pipe.predict_proba(prep["f_cal"][i]) for i in p_idx}
        for cls_id, cname, _ in CLASS_SPEC:
            suppress_ci = (cname == "LnFwr")
            h_sc = (1.0 - h_probs[:, 0]) if cls_id == -1 else h_probs[:, cls_id]
            h_yb = (y_h > 0).astype(int) if cls_id == -1 else (y_h == cls_id).astype(int)
            th = tune_threshold_on_healthy(h_yb, h_sc, h_subj_sub)
            p_recs = [
                {"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": (1.0 - p_probs_map[i][:, 0]) if cls_id == -1 else p_probs_map[i][:, cls_id]}
                for i in p_idx
            ]
            ci_10 = subject_bootstrap_ci(p_recs, cls_id, th, args.min_event_frames, args.min_alarm_frames, n_boot=args.n_boot)
            ev_15 = evaluate_frame_and_event_pooled(p_recs, cls_id, th, 15, args.min_alarm_frames)
            row = _build_primary_row(f"{mname} (Causal-Cal)", cname, th, ci_10, ev_15, suppress_ci=suppress_ci)
            primary_rows.append(row)

    # 3. DL Comparators (ST-GCN Only vs Dual-Stream)
    clips_all, po_all, cf_all, y_all_clip, refs_all = _extract_causal_skeleton_clips(seqs, prep["f_cal"], step=5, clip_len=15)
    h_mask = np.isin(refs_all[:, 0], h_idx)
    p_mask = np.isin(refs_all[:, 0], p_idx)

    for mname, use_bio in [("ST-GCN (Skeleton Only)", False), ("Dual-Stream Biomech-STGCN", True)]:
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
            suppress_ci = (cname == "LnFwr")
            h_sc = (1.0 - h_probs[:, 0]) if cls_id == -1 else h_probs[:, cls_id]
            h_yb = (h_y_c > 0).astype(int) if cls_id == -1 else (h_y_c == cls_id).astype(int)
            th = tune_threshold_on_healthy(h_yb, h_sc, h_subj_c)
            p_recs = [
                {"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": (1.0 - p_probs_map[i][:, 0]) if cls_id == -1 else p_probs_map[i][:, cls_id]}
                for i in p_idx
            ]
            ci_10 = subject_bootstrap_ci(p_recs, cls_id, th, args.min_event_frames, args.min_alarm_frames, n_boot=args.n_boot)
            ev_15 = evaluate_frame_and_event_pooled(p_recs, cls_id, th, 15, args.min_alarm_frames)
            row = _build_primary_row(mname, cname, th, ci_10, ev_15, suppress_ci=suppress_ci)
            primary_rows.append(row)
            print(
                f"  {mname:39s} | {cname:7s} | AUC={row['Frame_AUC_95CI']:20s} | Ev={row['Event_DetRate_10f_95CI']:20s} | PreAct={str(row['PreActive_pct']):>5s}% | PostLat={str(row['PostOnset_Latency_s']):>4s}s | NC_Time={row['NoComp_Alarm_Time_pct']:5.1f}%",
                flush=True,
            )

    primary_df = pd.DataFrame(primary_rows)
    primary_df.to_csv(tables_dir / "trsp_primary_zeroshot_patients.csv", index=False)

    # 4. Secondary Analysis 1 & 2: Patient-Only LOSO (Pooled + Median Per-Patient AUC!) vs Random-Frame Leakage
    patient_ids = sorted(set(seqs[i].subject for i in p_idx))
    sec_rows = []
    for mname in build_classical_baselines("multiclass").keys():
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

        for cls_id, cname, _ in CLASS_SPEC:
            suppress_ci = (cname == "LnFwr")
            th_med = float(np.median(oof_ths[cls_id]))
            p_recs = [
                {"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": (1.0 - oof_probs[i][:, 0]) if cls_id == -1 else oof_probs[i][:, cls_id]}
                for i in p_idx
            ]
            ci_10 = subject_bootstrap_ci(p_recs, cls_id, th_med, args.min_event_frames, args.min_alarm_frames, n_boot=args.n_boot)
            sec_rows.append(
                {
                    "Analysis": "Patient_LOSO_9Fold",
                    "Method": mname,
                    "Class": cname,
                    "Pos_Patients": int(ci_10["Pos_Patients"][0]),
                    "Pooled_AUC_95CI": _fmt_ci(ci_10["Frame_AUC"], suppress_ci=suppress_ci),
                    "Median_PerPatient_AUC": round(ci_10["Median_Pat_AUC"][0], 3) if np.isfinite(ci_10["Median_Pat_AUC"][0]) else np.nan,
                    "NoComp_Alarm_Time_pct": round(ci_10["NoComp_Alarm_Time_pct"][0], 1),
                }
            )

        # Leaked Random Frame Split
        X_all_p = np.vstack([prep["f_cal"][i] for i in p_idx])
        y_all_p = np.concatenate([seqs[i].labels for i in p_idx])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        leaked_p = np.zeros((len(y_all_p), 4), dtype=np.float32)
        for tr_f, te_f in skf.split(X_all_p, y_all_p):
            pipe = build_classical_baselines("multiclass")[mname]
            pipe.fit(X_all_p[tr_f[::3]], y_all_p[tr_f[::3]])
            leaked_p[te_f] = pipe.predict_proba(X_all_p[te_f])
        offset = 0
        leaked_map = {}
        for i in p_idx:
            nf = len(seqs[i].labels)
            leaked_map[i] = leaked_p[offset : offset + nf]
            offset += nf
        for cls_id, cname, _ in CLASS_SPEC:
            p_recs = [
                {"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": (1.0 - leaked_map[i][:, 0]) if cls_id == -1 else leaked_map[i][:, cls_id]}
                for i in p_idx
            ]
            m_lk = evaluate_frame_and_event_pooled(p_recs, cls_id, 0.5, args.min_event_frames, args.min_alarm_frames)
            sec_rows.append(
                {
                    "Analysis": "Patient_Leaked_RandomFrame",
                    "Method": mname,
                    "Class": cname,
                    "Pos_Patients": int(m_lk["Pos_Patients"]),
                    "Pooled_AUC_95CI": f"{m_lk['Frame_AUC']:.3f} (leaked)",
                    "Median_PerPatient_AUC": round(m_lk["Median_Pat_AUC"], 3) if np.isfinite(m_lk["Median_Pat_AUC"]) else np.nan,
                    "NoComp_Alarm_Time_pct": round(m_lk["NoComp_Alarm_Time_pct"], 1),
                }
            )
    pd.DataFrame(sec_rows).to_csv(tables_dir / "trsp_secondary_loso_and_leakage.csv", index=False)

    # =========================================================================
    # POST-HOC EXPLORATORY FIGURE 3: Amplitude Comparison (Healthy Scripted vs Patient Spontaneous vs Patient NoComp)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.3), dpi=220)
    amp_specs = [
        (1, "ShElev", "shelev_cal", "Shoulder Elevation Δ\n(torso-normalized units)"),
        (2, "TrRot", "trrot_cal", "Trunk Axial Rotation |Δ°|\n(degrees)"),
        (3, "LnFwr", "lnfwr_cal", "Trunk Forward Lean Δ°\n(degrees)"),
    ]
    amp_summary_rows = []
    for ax, (cid, cname, col_key, ylabel) in zip(axes, amp_specs):
        h_comp = np.concatenate([prep["ind"][i][col_key][seqs[i].labels == cid] for i in h_idx if np.any(seqs[i].labels == cid)])
        p_comp = np.concatenate([prep["ind"][i][col_key][seqs[i].labels == cid] for i in p_idx if np.any(seqs[i].labels == cid)])
        p_nocomp = np.concatenate([prep["ind"][i][col_key][seqs[i].labels == 0] for i in p_idx])
        th = locked_thresholds[f"{cname}_cal"]

        amp_summary_rows.append(
            {
                "Class": cname,
                "Healthy_Scripted_Med_IQR": f"{np.median(h_comp):.2f} [{np.percentile(h_comp,25):.2f}, {np.percentile(h_comp,75):.2f}]",
                "Patient_Spontaneous_Med_IQR": f"{np.median(p_comp):.2f} [{np.percentile(p_comp,25):.2f}, {np.percentile(p_comp,75):.2f}]",
                "Patient_NoComp_Med_IQR": f"{np.median(p_nocomp):.2f} [{np.percentile(p_nocomp,25):.2f}, {np.percentile(p_nocomp,75):.2f}]",
                "Healthy_Tuned_Threshold": round(th, 3),
            }
        )

        # Clip extreme 1% display outliers for readable violin/box visualization (stats use unclipped data)
        lo_v, hi_v = np.percentile(np.r_[h_comp, p_comp, p_nocomp], [1, 99])
        bp = ax.boxplot(
            [p_nocomp, p_comp, h_comp],
            positions=[0, 1, 2],
            widths=0.50,
            patch_artist=True,
            showfliers=False,
        )
        for patch, c in zip(bp["boxes"], ["#CBD5E1", "#60A5FA", "#F59E0B"]):
            patch.set_facecolor(c)
        for med in bp["medians"]:
            med.set_color("#111827")
            med.set_linewidth(1.8)
        ax.axhline(th, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Healthy threshold ({th:.2f})")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Patient\nNoComp", "Patient\nSpontaneous", "Healthy\nScripted"], fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_ylim(lo_v - 0.1 * (hi_v - lo_v), hi_v + 0.15 * (hi_v - lo_v))
        ax.set_title(f"{cname}\n(Med: {np.median(p_nocomp):.2f} / {np.median(p_comp):.2f} / {np.median(h_comp):.2f})", fontsize=9.5)
        ax.legend(loc="upper left", fontsize=7.8, frameon=True)
        ax.grid(axis="y", alpha=0.25)

    pd.DataFrame(amp_summary_rows).to_csv(tables_dir / "trsp_posthoc_amplitude_comparison.csv", index=False)
    fig.suptitle("Post-Hoc Exploratory: Why Transfer Fails — Healthy Scripted vs. Stroke Patient Spontaneous Compensation Amplitudes", fontsize=10.5, y=1.02)
    fig.tight_layout()
    fig.savefig(figs_dir / "fig3_posthoc_amplitude_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # POST-HOC EXPLORATORY FIGURE 4: Threshold vs. Event Detection Rate & NoComp Alarm Time %
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.1), dpi=220)
    for ax, (cid, cname, col_key, _) in zip(axes, amp_specs):
        p_recs = indicator_patient_recs["cal"][cname]
        all_p_vals = np.concatenate([r["score"] for r in p_recs])
        th_healthy = locked_thresholds[f"{cname}_cal"]
        sweep = np.unique(np.r_[np.quantile(all_p_vals, np.linspace(0.10, 0.99, 45)), th_healthy])
        det_rates, nc_times = [], []
        for th_v in sweep:
            m = evaluate_frame_and_event_pooled(p_recs, cid, float(th_v), args.min_event_frames, args.min_alarm_frames)
            det_rates.append(m["Event_DetRate"])
            nc_times.append(m["NoComp_Alarm_Time_pct"])
        m_h = evaluate_frame_and_event_pooled(p_recs, cid, float(th_healthy), args.min_event_frames, args.min_alarm_frames)
        ax.plot(nc_times, det_rates, color="#2563EB", linewidth=2.0, label="Threshold sweep (descriptive)")
        ax.scatter([m_h["NoComp_Alarm_Time_pct"]], [m_h["Event_DetRate"]], color="#DC2626", s=65, zorder=5, label=f"Healthy threshold ({th_healthy:.2f})")
        ax.set_xlabel("NoComp Time Under False Alarm (%)")
        ax.set_ylabel("Event Detection Rate (≥10 frames)")
        ax.set_xlim(-2, 102)
        ax.set_ylim(-0.04, 1.05)
        ax.set_title(f"{cname} Tradeoff\n(Healthy th: Det={m_h['Event_DetRate']:.2f}, NC Alarm={m_h['NoComp_Alarm_Time_pct']:.1f}%)", fontsize=9.2)
        ax.legend(loc="lower right", fontsize=7.8, frameon=True)
        ax.grid(alpha=0.25)

    fig.suptitle("Post-Hoc Exploratory: Event Detection vs. NoComp False-Alarm Time Burden Across Thresholds (Stroke Patients P01–P09)", fontsize=10.3, y=1.02)
    fig.tight_layout()
    fig.savefig(figs_dir / "fig4_posthoc_threshold_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    print("\n[Done] TRSP v1.1 tables, LOSO diagnosis, and post-hoc figures saved!", flush=True)


if __name__ == "__main__":
    main()
