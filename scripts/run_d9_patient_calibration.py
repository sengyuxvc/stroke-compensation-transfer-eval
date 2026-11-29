"""Locked Deviation D9: Patient-Level Threshold Calibration & Calibration-Duration Dose-Response on TRSP.

Strictly implements ANALYSIS_PLAN.md v1.5 (locked in Git commit 8e330cd prior to writing or executing this script).
Zero calibration code was run prior to commit 8e330cd.

Key Locked Rules (ANALYSIS_PLAN.md v1.5, Section 6):
- Cohort: TRSP stroke patients P01-P09 (34 sequences, 20,935 frames).
- Deterministic split (alphabetical by condition; acquisition order unavailable in TRSP):
    * CAL  = seq[0] per patient (9 sequences, 4,731 frames; 4,115 post-baseline NoComp frames)
    * EVAL = seq[1..end] per patient (25 sequences, 16,204 frames; 491.1 s NoComp)
- Primary calibrated detectors: causal 30-frame baseline-calibrated single indicators
  (ShElev, TrRot, LnFwr; definitions locked in 721707c; AnyComp explicitly excluded).
- Primary comparison: C1-free(Q95) minus C0 on TrRot (n=5 pos patients / 36 events in EVAL; 9 patients for NoComp%),
  co-primary paired outcomes: Delta NoComp Alarm Time%, Delta Event Detection Rate (>=10f), Delta Frame F1
  (plus Delta Operating Tradeoff Index = Event Det - NoComp Alarm proportion).
- Sensitivity strategies: C1-free(Q90, Q99), C1-floor(Q90/Q95/Q99), C1-unlabeled(Q90/Q95/Q99),
  pre-calibration Jump-Only artifact removal, 4-patient >=15s uncensored dose-response subset,
  C3 (cross-patient LOSO population threshold using the other 8 patients' complete sequences),
  C2 (case-level descriptive only; zero CIs), and frozen healthy-trained ST-GCN Only (descriptive only).
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.skeleton_schema import JOINT_INDEX
from src.datasets.loaders import TRSPSequence, load_trsp_sequences
from src.evaluation.event_metrics import (
    compute_sequence_event_stats,
    extract_contiguous_runs,
    tune_threshold_on_healthy,
)
from src.features.causal_biomechanics import build_causal_frame_feature_matrix, compute_causal_indicators
import torch
import src.models.dual_stream as _ds_mod
_ds_mod._select_device = lambda: torch.device("cpu")
from src.models.dual_stream import fit_and_predict_dual_stream

D9_LOCK_COMMIT = "8e330cd"
CLASSES_D9 = [
    (1, "ShElev", "shelev_cal", "ShElev_cal"),
    (2, "TrRot", "trrot_cal", "TrRot_cal"),
    (3, "LnFwr", "lnfwr_cal", "LnFwr_cal"),
]
DOSE_GRID_SEC = [3, 5, 10, 15, None]  # None = full post-baseline CAL
FPS = 30.0
BASELINE_FRAMES = 30
MIN_EVENT_FRAMES = 10
MIN_ALARM_FRAMES = 5
N_BOOT = 1000
BOOT_SEED = 42


def detect_jump_only_mask(
    coords: np.ndarray, cname: str, jump_thresh: float = 0.15, pad_frames: int = 2
) -> np.ndarray:
    """Strictly non-circular indicator-specific Jump-Only artifact mask (matches ANALYSIS_PLAN Section 4.3)."""
    t_len = coords.shape[0]
    if cname == "LnFwr":
        joints = [JOINT_INDEX["SpineBase"], JOINT_INDEX["SpineShoulder"]]
    else:
        joints = [JOINT_INDEX["SpineShoulder"], JOINT_INDEX["ShoulderLeft"], JOINT_INDEX["ShoulderRight"]]
    pts = coords[:, joints, :]
    disp = np.linalg.norm(np.diff(pts, axis=0), axis=-1).max(axis=1)
    jump_raw = np.zeros(t_len, dtype=bool)
    jump_raw[1:] = disp > jump_thresh
    jump_mask = jump_raw.copy()
    for idx in np.where(jump_raw)[0]:
        jump_mask[max(0, idx - pad_frames) : min(t_len, idx + pad_frames + 1)] = True
    return jump_mask


def _precompute_per_subject_stats(
    eval_records: List[Dict],
    target_class: int,
    th_by_subject: Dict[str, float],
) -> Dict[str, Dict[str, object]]:
    """Precompute exact sufficient statistics per patient so subject-clustered Bootstrap is O(9) per draw."""
    stats: Dict[str, Dict[str, object]] = {}
    for rec in eval_records:
        subj = rec["subject"]
        if subj not in stats:
            stats[subj] = {
                "tp": 0, "fp": 0, "fn": 0, "pos_f": 0,
                "ev": 0, "det": 0, "pre": 0, "fa": 0,
                "nc_f": 0, "nc_al_f": 0, "nc_min": 0.0,
                "lats": [],
            }
        st = stats[subj]
        th = th_by_subject[subj]
        y_seq = rec["y_true"]
        s_seq = rec["score"]
        y_bin = (y_seq == target_class).astype(int)
        pred_bin = (s_seq >= th).astype(int)
        nocomp_mask = y_seq == 0

        st["tp"] += int(np.sum((y_bin == 1) & (pred_bin == 1)))
        st["fp"] += int(np.sum((y_bin == 0) & (pred_bin == 1)))
        st["fn"] += int(np.sum((y_bin == 1) & (pred_bin == 0)))
        st["pos_f"] += int(np.sum(y_bin == 1))

        ev = compute_sequence_event_stats(
            y_bin, pred_bin, nocomp_mask,
            min_event_frames=MIN_EVENT_FRAMES,
            min_alarm_frames=MIN_ALARM_FRAMES,
            fps=FPS,
        )
        st["ev"] += ev["n_events"]
        st["det"] += ev["n_detected"]
        st["pre"] += ev["n_pre_active"]
        st["fa"] += ev["false_alarms"]
        st["nc_f"] += ev["nocomp_frames"]
        st["nc_al_f"] += ev["nocomp_alarm_frames"]
        st["nc_min"] += ev["nocomp_minutes"]
        st["lats"].extend(ev["post_onset_latencies_sec"])
    return stats


def _aggregate_subject_stats(stats: Dict[str, Dict[str, object]], drawn_subjs: List[str]) -> Dict[str, float]:
    tp = fp = fn = pos_f = tot_ev = tot_det = tot_pre = tot_fa = tot_nc_f = tot_nc_al = 0
    tot_nc_min = 0.0
    pos_set = set()
    lats: List[float] = []
    for s in drawn_subjs:
        st = stats[s]
        tp += st["tp"]; fp += st["fp"]; fn += st["fn"]; pos_f += st["pos_f"]
        tot_ev += st["ev"]; tot_det += st["det"]; tot_pre += st["pre"]; tot_fa += st["fa"]
        tot_nc_f += st["nc_f"]; tot_nc_al += st["nc_al_f"]; tot_nc_min += st["nc_min"]
        if st["pos_f"] > 0:
            pos_set.add(s)
        if st["lats"]:
            lats.extend(st["lats"])
    denom_f1 = 2 * tp + fp + fn
    f1 = float(2 * tp / denom_f1) if (pos_f > 0 and denom_f1 > 0) else (0.0 if pos_f > 0 else float("nan"))
    ev_det = float(tot_det / tot_ev) if tot_ev > 0 else float("nan")
    pre_act = float(100.0 * tot_pre / tot_det) if tot_det > 0 else float("nan")
    post_lat = float(np.median(lats)) if lats else float("nan")
    fa_min = float(tot_fa / tot_nc_min) if tot_nc_min > 0 else float("nan")
    nc_pct = float(100.0 * tot_nc_al / tot_nc_f) if tot_nc_f > 0 else float("nan")
    tradeoff = float(ev_det - nc_pct / 100.0) if (np.isfinite(ev_det) and np.isfinite(nc_pct)) else float("nan")
    return {
        "Pos_Patients": float(len(pos_set)),
        "Events_10f": float(tot_ev),
        "Frame_F1": f1,
        "Event_DetRate": ev_det,
        "NoComp_Alarm_Time_pct": nc_pct,
        "FA_per_min": fa_min,
        "PreActive_pct": pre_act,
        "PostOnset_Latency_s": post_lat,
        "Tradeoff_Index": tradeoff,
    }


def evaluate_eval_set_per_subject(
    eval_records: List[Dict],
    target_class: int,
    th_by_subject: Dict[str, float],
) -> Dict[str, float]:
    """Evaluate pooled frame/event metrics on EVAL using per-subject thresholds th_by_subject[subj]."""
    stats = _precompute_per_subject_stats(eval_records, target_class, th_by_subject)
    return _aggregate_subject_stats(stats, sorted(stats.keys()))


def subject_bootstrap_per_subject_th(
    eval_records: List[Dict],
    target_class: int,
    th_by_subject: Dict[str, float],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Tuple[float, float, float, int]]:
    """Subject-clustered percentile Bootstrap (B=1,000, seed=42) with finite-value filtering."""
    stats = _precompute_per_subject_stats(eval_records, target_class, th_by_subject)
    subjs = sorted(stats.keys())
    pt = _aggregate_subject_stats(stats, subjs)
    rng = np.random.default_rng(seed)

    keys = ["Frame_F1", "Event_DetRate", "NoComp_Alarm_Time_pct", "FA_per_min", "Tradeoff_Index", "PreActive_pct", "PostOnset_Latency_s"]
    boots = {k: [] for k in keys}
    for _ in range(n_boot):
        drawn = list(rng.choice(subjs, size=len(subjs), replace=True))
        m = _aggregate_subject_stats(stats, drawn)
        for k in keys:
            boots[k].append(m[k])

    out: Dict[str, Tuple[float, float, float, int]] = {}
    for k in keys:
        arr = np.asarray(boots[k], dtype=float)
        fin = arr[np.isfinite(arr)]
        if len(fin) >= 20:
            lo, hi = float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))
        else:
            lo, hi = float("nan"), float("nan")
        out[k] = (pt[k], lo, hi, int(len(fin)))
    out["Pos_Patients"] = (pt["Pos_Patients"], float("nan"), float("nan"), n_boot)
    out["Events_10f"] = (pt["Events_10f"], float("nan"), float("nan"), n_boot)
    return out


def paired_bootstrap_delta(
    eval_records: List[Dict],
    target_class: int,
    th_strat: Dict[str, float],
    th_ctrl: Dict[str, float],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Tuple[float, float, float, int]]:
    """Paired subject-clustered Bootstrap delta (strategy minus control) on identical patient resamples."""
    st_s = _precompute_per_subject_stats(eval_records, target_class, th_strat)
    st_c = _precompute_per_subject_stats(eval_records, target_class, th_ctrl)
    subjs = sorted(st_s.keys())
    m_s = _aggregate_subject_stats(st_s, subjs)
    m_c = _aggregate_subject_stats(st_c, subjs)
    rng = np.random.default_rng(seed)

    keys = ["NoComp_Alarm_Time_pct", "Event_DetRate", "Frame_F1", "Tradeoff_Index", "FA_per_min"]
    deltas = {k: [] for k in keys}
    for _ in range(n_boot):
        drawn = list(rng.choice(subjs, size=len(subjs), replace=True))
        ms = _aggregate_subject_stats(st_s, drawn)
        mc = _aggregate_subject_stats(st_c, drawn)
        for k in keys:
            deltas[k].append(ms[k] - mc[k])

    out: Dict[str, Tuple[float, float, float, int]] = {}
    for k in keys:
        pt_d = m_s[k] - m_c[k]
        arr = np.asarray(deltas[k], dtype=float)
        fin = arr[np.isfinite(arr)]
        if len(fin) >= 20:
            lo, hi = float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))
        else:
            lo, hi = float("nan"), float("nan")
        out[k] = (pt_d, lo, hi, int(len(fin)))
    return out


def _fmt(t: Tuple[float, float, float, int], decimals: int = 3, suppress_ci: bool = False, pct: bool = False) -> str:
    pt, lo, hi, _ = t
    if not np.isfinite(pt):
        return "NA"
    s_pt = f"{pt:.{decimals}f}" + ("%" if pct else "")
    if suppress_ci or not (np.isfinite(lo) and np.isfinite(hi)):
        return s_pt + (" (desc., n=1)" if suppress_ci else "")
    s_lo = f"{lo:.{decimals}f}" + ("%" if pct else "")
    s_hi = f"{hi:.{decimals}f}" + ("%" if pct else "")
    return f"{s_pt} ({s_lo} to {s_hi})"


def _fmt_signed(t: Tuple[float, float, float, int], decimals: int = 3, suppress_ci: bool = False, pct: bool = False) -> str:
    pt, lo, hi, _ = t
    if not np.isfinite(pt):
        return "NA"
    s_pt = f"{pt:+.{decimals}f}" + ("%" if pct else "")
    if suppress_ci or not (np.isfinite(lo) and np.isfinite(hi)):
        return s_pt + (" (desc., n=1)" if suppress_ci else "")
    s_lo = f"{lo:+.{decimals}f}" + ("%" if pct else "")
    s_hi = f"{hi:+.{decimals}f}" + ("%" if pct else "")
    return f"{s_pt} ({s_lo} to {s_hi})"


def compute_patient_quantile_threshold(
    cal_score: np.ndarray,
    cal_labels: np.ndarray,
    q: float,
    unlabeled: bool = False,
    duration_sec: int | None = None,
    jump_mask: np.ndarray | None = None,
) -> Tuple[float, int, bool]:
    """Compute quantile q on post-baseline CAL frames (t>=30), optionally filtered by NoComp and/or Jump-Only.

    Returns: (threshold, n_frames_used, reached_full_duration)
    """
    s_post = cal_score[BASELINE_FRAMES:]
    y_post = cal_labels[BASELINE_FRAMES:]
    valid = np.ones(len(s_post), dtype=bool)
    if not unlabeled:
        valid &= (y_post == 0)
    if jump_mask is not None:
        valid &= (~jump_mask[BASELINE_FRAMES:])
    pool = s_post[valid]
    if len(pool) == 0:
        # Fallback if artifact filter removes everything (should not happen)
        pool = s_post
    if duration_sec is not None:
        target_n = int(duration_sec * FPS)
        reached = len(pool) >= target_n
        used = pool[:target_n]
    else:
        reached = True
        used = pool
    return float(np.quantile(used, q)), int(len(used)), bool(reached)


def _extract_causal_skeleton_clips(
    seqs: List[TRSPSequence], feat_list: List[np.ndarray], step: int = 5, clip_len: int = 15
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    probs_strided: np.ndarray, refs: np.ndarray, target_seq_indices: List[int], seqs: List[TRSPSequence]
) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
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


def _parse_ci_bounds(ci_str: str) -> Tuple[float, float]:
    import re
    m = re.search(r"\(([-+]?\d*\.?\d+)%?\s+to\s+([-+]?\d*\.?\d+)%?\)", str(ci_str))
    if not m:
        return (float("nan"), float("nan"))
    return float(m.group(1)), float(m.group(2))


def plot_d9_operating_space(main_df: pd.DataFrame, paired_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 4: Operating space comparing C0, C1-free (Q90/Q95/Q99), C1-floor(Q95), C1-unlabeled(Q95), and C3."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True)

    strat_styles = [
        ("C0 (Healthy Locked)", "C0: Healthy locked", "#D55E00", "X", 110, 5),
        ("C1-free (Q90)", "C1-free (Q90)", "#56B4E9", "o", 65, 3),
        ("C1-free (Q95)", "C1-free (Q95, Primary)", "#0072B2", "o", 115, 6),
        ("C1-free (Q99)", "C1-free (Q99)", "#003F6B", "o", 65, 3),
        ("C1-floor (Q95)", "C1-floor (Q95, Conservative)", "#009E73", "s", 85, 4),
        ("C1-unlabeled (Q95)", "C1-unlabeled (Q95, Zero-label)", "#CC79A7", "D", 80, 4),
        ("C3 (Cross-Patient LOSO)", "C3: Cross-patient LOSO", "#E69F00", "^", 95, 4),
    ]

    panels = [
        ("TrRot", "A. Axial Trunk Rotation (Primary)\nn = 5 pos. patients, 36 EVAL events"),
        ("ShElev", "B. Shoulder Elevation (Exploratory)\nn = 3 pos. patients, 16 EVAL events"),
        ("LnFwr", "C. Trunk Forward Lean (Descriptive)\nn = 1 pos. patient (P08), 4 EVAL events"),
    ]

    for ax, (cname, title) in zip(axes, panels):
        sub = main_df[main_df["Class"] == cname].set_index("Strategy")
        # Connect Q99 -> Q95 -> Q90 of C1-free (quantile sensitivity sweep)
        xs_line = [sub.loc[s, "NoComp_Alarm_Time_pct"] for s in ["C1-free (Q99)", "C1-free (Q95)", "C1-free (Q90)"]]
        ys_line = [sub.loc[s, "Event_DetRate"] for s in ["C1-free (Q99)", "C1-free (Q95)", "C1-free (Q90)"]]
        ax.plot(xs_line, ys_line, color="#0072B2", linestyle="--", linewidth=1.2, alpha=0.65,
                label="C1-free quantile sweep (Q99→Q95→Q90)" if cname == "TrRot" else None, zorder=2)

        # In Panel A (Primary), draw 95% CI error bars for C0 and C1-free (Q95) so non-difference is visually immediate
        if cname == "TrRot":
            for err_key, err_col in [("C0 (Healthy Locked)", "#D55E00"), ("C1-free (Q95)", "#0072B2")]:
                r = sub.loc[err_key]
                x, y = float(r["NoComp_Alarm_Time_pct"]), float(r["Event_DetRate"])
                xlo, xhi = _parse_ci_bounds(r["NoComp_Alarm_Time_95CI"])
                ylo, yhi = _parse_ci_bounds(r["Event_DetRate_95CI"])
                if np.isfinite(xlo) and np.isfinite(ylo):
                    ax.errorbar(
                        [x], [y],
                        xerr=[[max(0.0, x - xlo)], [max(0.0, xhi - x)]],
                        yerr=[[max(0.0, y - ylo)], [max(0.0, yhi - y)]],
                        fmt="none", ecolor=err_col, elinewidth=1.0, capsize=2.8, alpha=0.55, zorder=2,
                    )

        # Hand-tuned non-overlapping label positions per panel
        label_offsets = {
            ("TrRot", "C0 (Healthy Locked)"): (-12.0, 0.25),
            ("TrRot", "C1-free (Q95)"): (12.0, 0.24),
            ("TrRot", "C1-floor (Q95)"): (-7.0, -0.18),
            ("TrRot", "C3 (Cross-Patient LOSO)"): (9.5, -0.16),
            ("ShElev", "C0 (Healthy Locked)"): (4.0, 0.12),
            ("ShElev", "C1-free (Q95)"): (4.5, -0.14),
            ("ShElev", "C1-floor (Q95)"): (-7.0, -0.14),
            ("ShElev", "C3 (Cross-Patient LOSO)"): (-15.5, 0.12),
            ("LnFwr", "C0 (Healthy Locked)"): (4.5, 0.06),
            ("LnFwr", "C1-free (Q95)"): (-18.5, -0.12),
            ("LnFwr", "C3 (Cross-Patient LOSO)"): (-13.0, -0.22),
        }
        for key, label, col, mk, sz, zo in strat_styles:
            if key not in sub.index:
                continue
            r = sub.loc[key]
            x = float(r["NoComp_Alarm_Time_pct"])
            y = float(r["Event_DetRate"])
            ax.scatter([x], [y], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.8, label=label if cname == "TrRot" else None, zorder=zo)
            if (cname, key) in label_offsets:
                short_map = {
                    "C0 (Healthy Locked)": "C0",
                    "C1-free (Q95)": "C1-free",
                    "C1-floor (Q95)": "C1-floor",
                    "C3 (Cross-Patient LOSO)": "C3",
                }
                short = short_map[key]
                f1v = float(r["Frame_F1"])
                dx, dy = label_offsets[(cname, key)]
                ax.annotate(f"{short} (F1={f1v:.2f})", (x, y), xytext=(x + dx, np.clip(y + dy, 0.03, 0.96)),
                            fontsize=7.3, color=col, fontweight="bold" if short == "C1-free" else "normal",
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.65))

        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
        ax.set_xlabel("NoComp False-Alarm Time (%) on Held-Out EVAL", fontsize=9)
        ax.set_xlim(-2, max(55, float(sub["NoComp_Alarm_Time_pct"].max()) + 8))
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, linestyle=":", alpha=0.4)

        if cname == "TrRot":
            pr = paired_df[(paired_df["Class"] == "TrRot") & (paired_df["Comparison"] == "C1-free (Q95) - C0")].iloc[0]
            box_txt = (
                f"Primary Paired Delta (C1-free Q95 − C0):\n"
                f"ΔNoComp%: {pr['Delta_NoComp_Alarm_Time_pct_95CI']}\n"
                f"ΔEvent Det: {pr['Delta_Event_DetRate_95CI']}\n"
                f"ΔFrame F1: {pr['Delta_Frame_F1_95CI']}"
            )
            ax.text(0.98, 0.03, box_txt, transform=ax.transAxes, fontsize=7.1, ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F9FB", edgecolor="#B0BEC5", lw=0.8))

    axes[0].set_ylabel("Event Detection Rate (≥10 frames) on Held-Out EVAL", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.1, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.11, 1, 0.99])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_d9_dose_response(
    dose_all: pd.DataFrame,
    dose_ge15: pd.DataFrame,
    main_df: pd.DataFrame,
    out_path: Path,
    c0_ge15_map: Dict[str, Dict[str, float]] | None = None,
) -> None:
    """Figure 5: Calibration duration dose-response (3s, 5s, 10s, 15s, full CAL) with matched >=15s C0 baseline."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.1, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.6), sharex=True)

    dose_order = ["3s", "5s", "10s", "15s", "Full"]
    x_pos = np.arange(len(dose_order))

    for col_i, (cname, ctitle, sub_note) in enumerate([
        ("TrRot", "A. Axial Trunk Rotation (Primary; all 9 pts: 5 pos. / 36 ev)", "≥15s subset (n=4: P05, P08 pos. / 19 ev)"),
        ("ShElev", "B. Shoulder Elevation (Exploratory; all 9 pts: 3 pos. / 16 ev)", "≥15s subset (n=4: P08 only / 6 ev)"),
    ]):
        sub_free = dose_all[(dose_all["Class"] == cname) & (dose_all["Strategy"] == "C1-free (Q95)")].set_index("Dose")
        sub_unlab = dose_all[(dose_all["Class"] == cname) & (dose_all["Strategy"] == "C1-unlabeled (Q95)")].set_index("Dose")
        sub_15 = dose_ge15[(dose_ge15["Class"] == cname) & (dose_ge15["Strategy"] == "C1-free (Q95)")].set_index("Dose")
        c0_row = main_df[(main_df["Class"] == cname) & (main_df["Strategy"] == "C0 (Healthy Locked)")].iloc[0]

        # Row 0: NoComp Alarm Time %
        ax0 = axes[0, col_i]
        y_f = [sub_free.loc[d, "NoComp_Alarm_Time_pct"] for d in dose_order]
        lo_f = [sub_free.loc[d, "NoComp_CI_lo"] for d in dose_order]
        hi_f = [sub_free.loc[d, "NoComp_CI_hi"] for d in dose_order]
        y_u = [sub_unlab.loc[d, "NoComp_Alarm_Time_pct"] for d in dose_order]
        y_15 = [sub_15.loc[d, "NoComp_Alarm_Time_pct"] for d in dose_order]

        ax0.fill_between(x_pos, lo_f, hi_f, color="#0072B2", alpha=0.16)
        ax0.plot(x_pos, y_f, "-o", color="#0072B2", lw=2.0, ms=6, label="C1-free Q95 (all 9 pts; shaded 95% CI)")
        ax0.plot(x_pos, y_u, "--D", color="#CC79A7", lw=1.5, ms=5, label="C1-unlabeled Q95 (all 9 pts)")
        ax0.axhline(float(c0_row["NoComp_Alarm_Time_pct"]), color="#D55E00", ls="-.", lw=1.4, label="C0 healthy locked (all 9 pts)")
        ax0.plot(x_pos, y_15, ":s", color="#009E73", lw=1.7, ms=5, label="C1-free Q95 (uncensored ≥15s subset, n=4)")
        if c0_ge15_map and cname in c0_ge15_map:
            ax0.axhline(float(c0_ge15_map[cname]["NoComp_Alarm_Time_pct"]), color="#009E73", ls="-.", lw=1.3, alpha=0.85,
                        label="C0 healthy locked (matched ≥15s subset, n=4)")
        ax0.set_title(ctitle, fontsize=9.4, fontweight="bold", pad=6)
        ax0.text(0.98, 0.96, sub_note, transform=ax0.transAxes, fontsize=7.4, ha="right", va="top", color="#00695C",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#F1F8F6", edgecolor="#A5D6A7", lw=0.7))
        if col_i == 0:
            ax0.set_ylabel("NoComp False-Alarm Time (%)", fontsize=9.1)
        ymax0 = max(hi_f + y_u + y_15 + [float(c0_row["NoComp_Alarm_Time_pct"])])
        if c0_ge15_map and cname in c0_ge15_map:
            ymax0 = max(ymax0, float(c0_ge15_map[cname]["NoComp_Alarm_Time_pct"]))
        ax0.set_ylim(0, max(35, ymax0 + 8))
        ax0.grid(True, ls=":", alpha=0.4)

        # Row 1: Event Detection Rate (>=10f)
        ax1 = axes[1, col_i]
        e_f = [sub_free.loc[d, "Event_DetRate"] for d in dose_order]
        elo_f = [sub_free.loc[d, "Event_Det_CI_lo"] for d in dose_order]
        ehi_f = [sub_free.loc[d, "Event_Det_CI_hi"] for d in dose_order]
        e_u = [sub_unlab.loc[d, "Event_DetRate"] for d in dose_order]
        e_15 = [sub_15.loc[d, "Event_DetRate"] for d in dose_order]

        ax1.fill_between(x_pos, elo_f, ehi_f, color="#0072B2", alpha=0.16)
        ax1.plot(x_pos, e_f, "-o", color="#0072B2", lw=2.0, ms=6)
        ax1.plot(x_pos, e_u, "--D", color="#CC79A7", lw=1.5, ms=5)
        ax1.axhline(float(c0_row["Event_DetRate"]), color="#D55E00", ls="-.", lw=1.4)
        ax1.plot(x_pos, e_15, ":s", color="#009E73", lw=1.7, ms=5)
        if c0_ge15_map and cname in c0_ge15_map:
            ax1.axhline(float(c0_ge15_map[cname]["Event_DetRate"]), color="#009E73", ls="-.", lw=1.3, alpha=0.85)
        if col_i == 0:
            ax1.set_ylabel("Event Detection Rate (≥10 frames)", fontsize=9.1)
        ax1.set_ylim(-0.04, 1.06)
        ax1.grid(True, ls=":", alpha=0.4)

        n_fulls = [int(sub_free.loc[d, "N_Full_Duration"]) for d in dose_order]
        xlabels = [
            f"{d}\n({nf}/9 full)" if d != "Full" else "Full\n(5.6–23.8 s)"
            for d, nf in zip(dose_order, n_fulls)
        ]
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(xlabels, fontsize=8.2)
        ax1.set_xlabel("Post-Baseline Calibration Duration in seq[0] (Right-Censored if Shorter)", fontsize=8.7)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.09, 1, 0.99])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Load locked 721707c healthy thresholds
    locked_params = json.loads((tables_dir / "locked_trsp_params.json").read_text(encoding="utf-8"))
    healthy_th = locked_params["healthy_thresholds"]

    # Load all TRSP sequences
    seqs = load_trsp_sequences(PROJECT_ROOT / "data/raw/trsp")
    h_idx = [i for i, s in enumerate(seqs) if s.cohort == "healthy"]
    p_idx = [i for i, s in enumerate(seqs) if s.cohort == "stroke_patient"]
    inds = [compute_causal_indicators(s.coords, baseline_frames=BASELINE_FRAMES) for s in seqs]

    # Deterministic alphabetical split per patient
    by_pat_idx: Dict[str, List[int]] = {}
    for i in p_idx:
        by_pat_idx.setdefault(seqs[i].subject, []).append(i)
    patient_ids = sorted(by_pat_idx.keys())
    assert len(patient_ids) == 9, f"Expected 9 stroke patients, got {len(patient_ids)}"

    cal_idx_by_pat: Dict[str, int] = {}
    eval_idx_by_pat: Dict[str, List[int]] = {}
    for pid in patient_ids:
        sorted_is = sorted(by_pat_idx[pid], key=lambda idx: seqs[idx].condition)
        cal_idx_by_pat[pid] = sorted_is[0]
        eval_idx_by_pat[pid] = sorted_is[1:]

    # Strict zero-leakage & frame-count assertions matching ANALYSIS_PLAN.md v1.5 Section 6.1
    cal_set = set(cal_idx_by_pat.values())
    eval_set = set(i for lst in eval_idx_by_pat.values() for i in lst)
    assert len(cal_set & eval_set) == 0, "LEAKAGE DETECTED: CAL and EVAL share sequence indices!"
    assert len(cal_set) == 9 and len(eval_set) == 25
    cal_frames = sum(len(seqs[i].labels) for i in cal_set)
    eval_frames = sum(len(seqs[i].labels) for i in eval_set)
    assert cal_frames == 4731 and eval_frames == 16204 and (cal_frames + eval_frames == 20935)
    print(f"[LOCK VERIFIED] Commit {D9_LOCK_COMMIT} | CAL={len(cal_set)} seqs ({cal_frames}f) | EVAL={len(eval_set)} seqs ({eval_frames}f) | Overlap=0")

    # Precompute Jump-Only artifact masks for all patient sequences
    jump_masks: Dict[Tuple[int, str], np.ndarray] = {}
    for i in p_idx:
        for _, cname, _, _ in CLASSES_D9:
            jump_masks[(i, cname)] = detect_jump_only_mask(seqs[i].coords, cname)

    main_rows = []
    paired_rows = []
    c2_rows = []
    per_pat_rows = []
    dose_all_rows = []
    dose_ge15_rows = []
    art_sens_rows = []

    ge15_pids = ["P01", "P05", "P07", "P08"]

    # =========================================================================
    # 1. Primary Biomechanical Single-Indicator Calibration Study (D9.2 - D9.4)
    # =========================================================================
    for cls_id, cname, ind_key, th_key in CLASSES_D9:
        suppress_ci = (cname == "LnFwr")  # Only n=1 positive patient (P08) in EVAL -> descriptive only
        c0_val = float(healthy_th[th_key])

        eval_recs = [
            {"subject": seqs[i].subject, "condition": seqs[i].condition, "y_true": seqs[i].labels, "score": inds[i][ind_key]}
            for pid in patient_ids for i in eval_idx_by_pat[pid]
        ]
        eval_recs_ge15 = [r for r in eval_recs if r["subject"] in ge15_pids]

        # Build threshold dictionaries for every strategy
        th_c0 = {pid: c0_val for pid in patient_ids}
        strat_ths: Dict[str, Dict[str, float]] = {"C0 (Healthy Locked)": th_c0}

        for q, qtag in [(0.90, "Q90"), (0.95, "Q95"), (0.99, "Q99")]:
            d_free, d_floor, d_unlab = {}, {}, {}
            for pid in patient_ids:
                ci = cal_idx_by_pat[pid]
                t_f, _, _ = compute_patient_quantile_threshold(inds[ci][ind_key], seqs[ci].labels, q, unlabeled=False)
                t_u, _, _ = compute_patient_quantile_threshold(inds[ci][ind_key], seqs[ci].labels, q, unlabeled=True)
                d_free[pid] = t_f
                d_floor[pid] = max(c0_val, t_f)
                d_unlab[pid] = t_u
            strat_ths[f"C1-free ({qtag})"] = d_free
            strat_ths[f"C1-floor ({qtag})"] = d_floor
            strat_ths[f"C1-unlabeled ({qtag})"] = d_unlab

        # C3: Cross-patient LOSO population threshold using the other 8 patients' COMPLETE sequences
        d_c3 = {}
        for pid in patient_ids:
            other_is = [i for opid in patient_ids if opid != pid for i in by_pat_idx[opid]]
            assert all(seqs[i].subject != pid for i in other_is), "C3 LEAKAGE!"
            sc_other = np.concatenate([inds[i][ind_key] for i in other_is])
            yb_other = np.concatenate([(seqs[i].labels == cls_id).astype(int) for i in other_is])
            sub_other = np.concatenate([np.full(len(seqs[i].labels), seqs[i].subject) for i in other_is])
            d_c3[pid] = tune_threshold_on_healthy(yb_other, sc_other, sub_other)
        strat_ths["C3 (Cross-Patient LOSO)"] = d_c3

        # Evaluate all strategies on fixed EVAL with subject-clustered Bootstrap
        for sname, th_map in strat_ths.items():
            ci_res = subject_bootstrap_per_subject_th(eval_recs, cls_id, th_map)
            main_rows.append({
                "Lock_Commit": D9_LOCK_COMMIT,
                "Class": cname,
                "Strategy": sname,
                "Pos_Patients_EVAL": int(ci_res["Pos_Patients"][0]),
                "Events_10f_EVAL": int(ci_res["Events_10f"][0]),
                "Median_Threshold": round(float(np.median(list(th_map.values()))), 4),
                "IQR_Threshold": f"{np.percentile(list(th_map.values()), 25):.4f}–{np.percentile(list(th_map.values()), 75):.4f}",
                "Event_DetRate": round(ci_res["Event_DetRate"][0], 4),
                "Event_DetRate_95CI": _fmt(ci_res["Event_DetRate"], 3, suppress_ci=suppress_ci),
                "NoComp_Alarm_Time_pct": round(ci_res["NoComp_Alarm_Time_pct"][0], 2),
                "NoComp_Alarm_Time_95CI": _fmt(ci_res["NoComp_Alarm_Time_pct"], 1, suppress_ci=False, pct=True),
                "Frame_F1": round(ci_res["Frame_F1"][0], 4),
                "Frame_F1_95CI": _fmt(ci_res["Frame_F1"], 3, suppress_ci=suppress_ci),
                "Tradeoff_Index": round(ci_res["Tradeoff_Index"][0], 4),
                "Tradeoff_Index_95CI": _fmt(ci_res["Tradeoff_Index"], 3, suppress_ci=suppress_ci),
                "FA_per_min": round(ci_res["FA_per_min"][0], 2),
                "FA_per_min_95CI": _fmt(ci_res["FA_per_min"], 2, suppress_ci=False),
                "PreActive_pct": round(ci_res["PreActive_pct"][0], 1) if np.isfinite(ci_res["PreActive_pct"][0]) else np.nan,
                "PostOnset_Latency_s": round(ci_res["PostOnset_Latency_s"][0], 2) if np.isfinite(ci_res["PostOnset_Latency_s"][0]) else np.nan,
                "Eff_Boot_Pos": int(ci_res["Event_DetRate"][3]),
            })

        # Paired Bootstrap deltas vs C0
        for comp_name in ["C1-free (Q95)", "C1-free (Q90)", "C1-free (Q99)", "C1-floor (Q95)", "C1-unlabeled (Q95)", "C3 (Cross-Patient LOSO)"]:
            pd_res = paired_bootstrap_delta(eval_recs, cls_id, strat_ths[comp_name], th_c0)
            paired_rows.append({
                "Lock_Commit": D9_LOCK_COMMIT,
                "Class": cname,
                "Comparison": f"{comp_name} - C0",
                "Is_Primary": (cname == "TrRot" and comp_name == "C1-free (Q95)"),
                "Delta_NoComp_Alarm_Time_pct": round(pd_res["NoComp_Alarm_Time_pct"][0], 2),
                "Delta_NoComp_Alarm_Time_pct_95CI": _fmt_signed(pd_res["NoComp_Alarm_Time_pct"], 1, suppress_ci=False, pct=True),
                "Delta_Event_DetRate": round(pd_res["Event_DetRate"][0], 4),
                "Delta_Event_DetRate_95CI": _fmt_signed(pd_res["Event_DetRate"], 3, suppress_ci=suppress_ci),
                "Delta_Frame_F1": round(pd_res["Frame_F1"][0], 4),
                "Delta_Frame_F1_95CI": _fmt_signed(pd_res["Frame_F1"], 3, suppress_ci=suppress_ci),
                "Delta_Tradeoff_Index": round(pd_res["Tradeoff_Index"][0], 4),
                "Delta_Tradeoff_Index_95CI": _fmt_signed(pd_res["Tradeoff_Index"], 3, suppress_ci=suppress_ci),
                "Delta_FA_per_min": round(pd_res["FA_per_min"][0], 2),
                "Delta_FA_per_min_95CI": _fmt_signed(pd_res["FA_per_min"], 2, suppress_ci=False),
                "Eff_Boot_Pos": int(pd_res["Event_DetRate"][3]),
            })

        # C2: Labeled Patient-Specific Youden's J on CAL — Case-Level Descriptive Only (zero CIs)
        for pid in patient_ids:
            ci = cal_idx_by_pat[pid]
            y_cal_bin = (seqs[ci].labels == cls_id).astype(int)
            n_cal_ev = len(extract_contiguous_runs(y_cal_bin == 1, min_len=MIN_EVENT_FRAMES))
            if n_cal_ev >= 1:
                th_c2 = tune_threshold_on_healthy(y_cal_bin, inds[ci][ind_key], np.full(len(y_cal_bin), pid))
                p_eval_recs = [r for r in eval_recs if r["subject"] == pid]
                m_c2 = evaluate_eval_set_per_subject(p_eval_recs, cls_id, {pid: th_c2})
                m_c0_p = evaluate_eval_set_per_subject(p_eval_recs, cls_id, {pid: c0_val})
                m_c1f_p = evaluate_eval_set_per_subject(p_eval_recs, cls_id, {pid: strat_ths["C1-free (Q95)"][pid]})
                c2_rows.append({
                    "Class": cname,
                    "Patient": pid,
                    "CAL_Seq": seqs[ci].condition,
                    "CAL_Pos_Events_10f": n_cal_ev,
                    "EVAL_Pos_Events_10f": int(m_c2["Events_10f"]),
                    "C0_Threshold": round(c0_val, 4),
                    "C1free_Q95_Threshold": round(strat_ths["C1-free (Q95)"][pid], 4),
                    "C2_Threshold": round(th_c2, 4),
                    "C0_Event_Det": round(m_c0_p["Event_DetRate"], 3) if np.isfinite(m_c0_p["Event_DetRate"]) else np.nan,
                    "C1free_Event_Det": round(m_c1f_p["Event_DetRate"], 3) if np.isfinite(m_c1f_p["Event_DetRate"]) else np.nan,
                    "C2_Event_Det": round(m_c2["Event_DetRate"], 3) if np.isfinite(m_c2["Event_DetRate"]) else np.nan,
                    "C0_NoComp_pct": round(m_c0_p["NoComp_Alarm_Time_pct"], 1),
                    "C1free_NoComp_pct": round(m_c1f_p["NoComp_Alarm_Time_pct"], 1),
                    "C2_NoComp_pct": round(m_c2["NoComp_Alarm_Time_pct"], 1),
                    "C0_F1": round(m_c0_p["Frame_F1"], 3) if np.isfinite(m_c0_p["Frame_F1"]) else np.nan,
                    "C1free_F1": round(m_c1f_p["Frame_F1"], 3) if np.isfinite(m_c1f_p["Frame_F1"]) else np.nan,
                    "C2_F1": round(m_c2["Frame_F1"], 3) if np.isfinite(m_c2["Frame_F1"]) else np.nan,
                })

        # Per-patient threshold & EVAL summary table (full transparency for P01-P09)
        for pid in patient_ids:
            p_eval_recs = [r for r in eval_recs if r["subject"] == pid]
            m0 = evaluate_eval_set_per_subject(p_eval_recs, cls_id, {pid: c0_val})
            m1f = evaluate_eval_set_per_subject(p_eval_recs, cls_id, {pid: strat_ths["C1-free (Q95)"][pid]})
            m1u = evaluate_eval_set_per_subject(p_eval_recs, cls_id, {pid: strat_ths["C1-unlabeled (Q95)"][pid]})
            m3 = evaluate_eval_set_per_subject(p_eval_recs, cls_id, {pid: strat_ths["C3 (Cross-Patient LOSO)"][pid]})
            per_pat_rows.append({
                "Class": cname,
                "Patient": pid,
                "EVAL_Events_10f": int(m0["Events_10f"]),
                "C0_Th": round(c0_val, 4),
                "C1free_Q95_Th": round(strat_ths["C1-free (Q95)"][pid], 4),
                "C1unlab_Q95_Th": round(strat_ths["C1-unlabeled (Q95)"][pid], 4),
                "C3_Th": round(strat_ths["C3 (Cross-Patient LOSO)"][pid], 4),
                "C0_NoComp_pct": round(m0["NoComp_Alarm_Time_pct"], 1),
                "C1free_NoComp_pct": round(m1f["NoComp_Alarm_Time_pct"], 1),
                "C1unlab_NoComp_pct": round(m1u["NoComp_Alarm_Time_pct"], 1),
                "C3_NoComp_pct": round(m3["NoComp_Alarm_Time_pct"], 1),
                "C0_Det": round(m0["Event_DetRate"], 3) if np.isfinite(m0["Event_DetRate"]) else np.nan,
                "C1free_Det": round(m1f["Event_DetRate"], 3) if np.isfinite(m1f["Event_DetRate"]) else np.nan,
                "C1unlab_Det": round(m1u["Event_DetRate"], 3) if np.isfinite(m1u["Event_DetRate"]) else np.nan,
                "C3_Det": round(m3["Event_DetRate"], 3) if np.isfinite(m3["Event_DetRate"]) else np.nan,
            })

        # Dose-response (3s, 5s, 10s, 15s, Full) on All 9 patients & >=15s 4-patient subset
        for s_label, q_val, is_unlab in [
            ("C1-free (Q95)", 0.95, False),
            ("C1-free (Q90)", 0.90, False),
            ("C1-free (Q99)", 0.99, False),
            ("C1-unlabeled (Q95)", 0.95, True),
        ]:
            for dur_s in DOSE_GRID_SEC:
                d_label = "Full" if dur_s is None else f"{dur_s}s"
                th_map_d = {}
                n_full = 0
                for pid in patient_ids:
                    ci = cal_idx_by_pat[pid]
                    th_v, _, reached = compute_patient_quantile_threshold(
                        inds[ci][ind_key], seqs[ci].labels, q_val, unlabeled=is_unlab, duration_sec=dur_s
                    )
                    th_map_d[pid] = th_v
                    if reached:
                        n_full += 1
                ci_d = subject_bootstrap_per_subject_th(eval_recs, cls_id, th_map_d)
                dose_all_rows.append({
                    "Class": cname,
                    "Strategy": s_label,
                    "Dose": d_label,
                    "N_Full_Duration": n_full,
                    "Median_Th": round(float(np.median(list(th_map_d.values()))), 4),
                    "NoComp_Alarm_Time_pct": round(ci_d["NoComp_Alarm_Time_pct"][0], 2),
                    "NoComp_CI_lo": round(ci_d["NoComp_Alarm_Time_pct"][1], 2),
                    "NoComp_CI_hi": round(ci_d["NoComp_Alarm_Time_pct"][2], 2),
                    "Event_DetRate": round(ci_d["Event_DetRate"][0], 4),
                    "Event_Det_CI_lo": round(ci_d["Event_DetRate"][1], 4) if not suppress_ci else np.nan,
                    "Event_Det_CI_hi": round(ci_d["Event_DetRate"][2], 4) if not suppress_ci else np.nan,
                    "Frame_F1": round(ci_d["Frame_F1"][0], 4),
                    "Tradeoff_Index": round(ci_d["Tradeoff_Index"][0], 4),
                    "FA_per_min": round(ci_d["FA_per_min"][0], 2),
                })

                # Uncensored >=15s subset (P01, P05, P07, P08) — descriptive (n=4 total, <=2 pos)
                if s_label in ("C1-free (Q95)", "C1-unlabeled (Q95)"):
                    m15 = evaluate_eval_set_per_subject(eval_recs_ge15, cls_id, {p: th_map_d[p] for p in ge15_pids})
                    dose_ge15_rows.append({
                        "Class": cname,
                        "Strategy": s_label,
                        "Dose": d_label,
                        "Subset": "P01,P05,P07,P08 (n=4, all >=15s)",
                        "Pos_Patients_EVAL": int(m15["Pos_Patients"]),
                        "Events_10f_EVAL": int(m15["Events_10f"]),
                        "NoComp_Alarm_Time_pct": round(m15["NoComp_Alarm_Time_pct"], 2),
                        "Event_DetRate": round(m15["Event_DetRate"], 4) if np.isfinite(m15["Event_DetRate"]) else np.nan,
                        "Frame_F1": round(m15["Frame_F1"], 4) if np.isfinite(m15["Frame_F1"]) else np.nan,
                    })

        # Pre-calibration Jump-Only Artifact Sensitivity
        for s_label, is_unlab in [("C1-free (Q95) [Jump-Only Pre-Cal]", False), ("C1-unlabeled (Q95) [Jump-Only Pre-Cal]", True)]:
            th_art = {}
            art_frames_removed = 0
            for pid in patient_ids:
                ci = cal_idx_by_pat[pid]
                jm = jump_masks[(ci, cname)]
                art_frames_removed += int(np.sum(jm[BASELINE_FRAMES:]))
                th_v, _, _ = compute_patient_quantile_threshold(
                    inds[ci][ind_key], seqs[ci].labels, 0.95, unlabeled=is_unlab, jump_mask=jm
                )
                th_art[pid] = th_v
            ci_a = subject_bootstrap_per_subject_th(eval_recs, cls_id, th_art)
            base_key = "C1-free (Q95)" if not is_unlab else "C1-unlabeled (Q95)"
            base_m = evaluate_eval_set_per_subject(eval_recs, cls_id, strat_ths[base_key])
            art_sens_rows.append({
                "Class": cname,
                "Strategy": s_label,
                "CAL_Post30_JumpFrames_Excluded": art_frames_removed,
                "Base_NoComp_pct": round(base_m["NoComp_Alarm_Time_pct"], 2),
                "JumpOnly_NoComp_pct": round(ci_a["NoComp_Alarm_Time_pct"][0], 2),
                "Base_Event_Det": round(base_m["Event_DetRate"], 4),
                "JumpOnly_Event_Det": round(ci_a["Event_DetRate"][0], 4),
                "Base_Frame_F1": round(base_m["Frame_F1"], 4),
                "JumpOnly_Frame_F1": round(ci_a["Frame_F1"][0], 4),
            })

    # =========================================================================
    # 2. Pre-Specified Secondary Descriptive Analysis: Frozen ST-GCN Only (D9.2)
    # =========================================================================
    print("Training frozen healthy-only ST-GCN Only (seed=42, epochs=12, MC=6, zero patient retraining)...", flush=True)
    f_cal_list = [build_causal_frame_feature_matrix(s.coords, baseline_frames=BASELINE_FRAMES, calibrated=True) for s in seqs]
    clips_all, po_all, cf_all, y_all_clip, refs_all = _extract_causal_skeleton_clips(seqs, f_cal_list, step=5, clip_len=15)
    h_mask = np.isin(refs_all[:, 0], h_idx)
    p_mask = np.isin(refs_all[:, 0], p_idx)

    p_tr_te, _, _ = fit_and_predict_dual_stream(
        clips_all[h_mask], po_all[h_mask], cf_all[h_mask], y_all_clip[h_mask],
        clips_all, po_all, cf_all,
        task="multiclass", num_classes=4, use_biomech=False,
        epochs=12, batch_size=256, mc_samples=6, seed=42,
    )
    h_probs = p_tr_te[h_mask]
    h_y_c = y_all_clip[h_mask]
    h_subj_c = np.array([seqs[int(si)].subject for si in refs_all[h_mask, 0]])
    p_probs_map = _interpolate_strided_probs(p_tr_te[p_mask], refs_all[p_mask], p_idx, seqs)

    stgcn_rows = []
    for cls_id, cname, _, _ in CLASSES_D9:
        th_h = tune_threshold_on_healthy((h_y_c == cls_id).astype(int), h_probs[:, cls_id], h_subj_c)
        eval_recs_dl = [
            {"subject": seqs[i].subject, "condition": seqs[i].condition, "y_true": seqs[i].labels, "score": p_probs_map[i][:, cls_id]}
            for pid in patient_ids for i in eval_idx_by_pat[pid]
        ]
        dl_strats: Dict[str, Dict[str, float]] = {"C0 (Healthy Locked)": {pid: th_h for pid in patient_ids}}
        d_f, d_fl, d_u, d_c3 = {}, {}, {}, {}
        for pid in patient_ids:
            ci = cal_idx_by_pat[pid]
            tf, _, _ = compute_patient_quantile_threshold(p_probs_map[ci][:, cls_id], seqs[ci].labels, 0.95, unlabeled=False)
            tu, _, _ = compute_patient_quantile_threshold(p_probs_map[ci][:, cls_id], seqs[ci].labels, 0.95, unlabeled=True)
            d_f[pid] = tf
            d_fl[pid] = max(th_h, tf)
            d_u[pid] = tu
            other_is = [i for opid in patient_ids if opid != pid for i in by_pat_idx[opid]]
            sc_o = np.concatenate([p_probs_map[i][:, cls_id] for i in other_is])
            yb_o = np.concatenate([(seqs[i].labels == cls_id).astype(int) for i in other_is])
            sb_o = np.concatenate([np.full(len(seqs[i].labels), seqs[i].subject) for i in other_is])
            d_c3[pid] = tune_threshold_on_healthy(yb_o, sc_o, sb_o)
        dl_strats["C1-free (Q95)"] = d_f
        dl_strats["C1-floor (Q95)"] = d_fl
        dl_strats["C1-unlabeled (Q95)"] = d_u
        dl_strats["C3 (Cross-Patient LOSO)"] = d_c3

        for sname, tmap in dl_strats.items():
            m = evaluate_eval_set_per_subject(eval_recs_dl, cls_id, tmap)
            stgcn_rows.append({
                "Model": "ST-GCN Only (Frozen Healthy Weights)",
                "Class": cname,
                "Strategy": sname,
                "Pos_Patients_EVAL": int(m["Pos_Patients"]),
                "Events_10f_EVAL": int(m["Events_10f"]),
                "Median_Th": round(float(np.median(list(tmap.values()))), 4),
                "Event_DetRate": round(m["Event_DetRate"], 3),
                "NoComp_Alarm_Time_pct": round(m["NoComp_Alarm_Time_pct"], 1),
                "Frame_F1": round(m["Frame_F1"], 3),
                "Tradeoff_Index": round(m["Tradeoff_Index"], 3),
                "FA_per_min": round(m["FA_per_min"], 2),
            })

    # Save all CSVs
    main_df = pd.DataFrame(main_rows)
    paired_df = pd.DataFrame(paired_rows)
    c2_df = pd.DataFrame(c2_rows)
    per_pat_df = pd.DataFrame(per_pat_rows)
    dose_all_df = pd.DataFrame(dose_all_rows)
    dose_ge15_df = pd.DataFrame(dose_ge15_rows)
    art_df = pd.DataFrame(art_sens_rows)
    stgcn_df = pd.DataFrame(stgcn_rows)

    main_df.to_csv(tables_dir / "d9_calibration_main_strategies.csv", index=False)
    paired_df.to_csv(tables_dir / "d9_primary_paired_deltas.csv", index=False)
    c2_df.to_csv(tables_dir / "d9_c2_case_level_descriptive.csv", index=False)
    per_pat_df.to_csv(tables_dir / "d9_per_patient_thresholds_and_eval.csv", index=False)
    dose_all_df.to_csv(tables_dir / "d9_dose_response_all9.csv", index=False)
    dose_ge15_df.to_csv(tables_dir / "d9_dose_response_ge15s_4patients.csv", index=False)
    art_df.to_csv(tables_dir / "d9_jump_only_artifact_sensitivity.csv", index=False)
    stgcn_df.to_csv(tables_dir / "d9_stgcn_only_secondary_descriptive.csv", index=False)

    # Render publication figures
    plot_d9_operating_space(main_df, paired_df, figs_dir / "D9_Figure4_calibration_operating_space.png")
    plot_d9_dose_response(dose_all_df, dose_ge15_df, main_df, figs_dir / "D9_Figure5_calibration_dose_response.png")

    # Print comprehensive audit summary
    print("\n=== D9 MAIN STRATEGIES ON FIXED EVAL (25 SEQS, 16,204 FRAMES) ===")
    print(main_df[["Class", "Strategy", "Event_DetRate_95CI", "NoComp_Alarm_Time_95CI", "Frame_F1_95CI", "Tradeoff_Index_95CI", "FA_per_min"]].to_string(index=False))

    print("\n=== D9 PAIRED DELTAS VS C0 (PRIMARY: TrRot C1-free Q95 - C0) ===")
    print(paired_df[["Class", "Comparison", "Is_Primary", "Delta_NoComp_Alarm_Time_pct_95CI", "Delta_Event_DetRate_95CI", "Delta_Frame_F1_95CI", "Delta_Tradeoff_Index_95CI"]].to_string(index=False))

    print("\n=== D9 C2 CASE-LEVEL DESCRIPTIVE (NO CIs) ===")
    print(c2_df.to_string(index=False))

    print("\n=== D9 JUMP-ONLY PRE-CALIBRATION ARTIFACT SENSITIVITY ===")
    print(art_df.to_string(index=False))

    print("\n=== D9 DOSE-RESPONSE (C1-free Q95, ALL 9 PTS) ===")
    print(dose_all_df[dose_all_df["Strategy"] == "C1-free (Q95)"][["Class", "Dose", "N_Full_Duration", "NoComp_Alarm_Time_pct", "Event_DetRate", "Frame_F1"]].to_string(index=False))

    print("\n=== D9 DOSE-RESPONSE (>=15s UNCENSORED 4-PATIENT SUBSET) ===")
    print(dose_ge15_df[dose_ge15_df["Strategy"] == "C1-free (Q95)"][["Class", "Dose", "NoComp_Alarm_Time_pct", "Event_DetRate", "Frame_F1"]].to_string(index=False))

    print("\n=== D9 SECONDARY DESCRIPTIVE: FROZEN ST-GCN ONLY ===")
    print(stgcn_df.to_string(index=False))
    print("\nSaved all 8 D9 CSV tables and 2 publication figures cleanly.")


if __name__ == "__main__":
    main()
