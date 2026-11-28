"""Frame-level and event-level compensation metrics with subject-clustered Bootstrap 95% CI.

Refined per Round-2 methodological review (ANALYSIS_PLAN.md v1.1):
- Separates Pre-Active Events (alarm already ON at event onset) from Post-Onset Detection Latency
  so continuous alarms cannot artificially report 0.00 s latency.
- Adds `NoComp_Alarm_Time_pct`: exact percentage of NoComp duration spent under false alarm.
- Computes both pooled metrics and median per-patient AUC across positive patients.
- Supports Always-Alarm and Never-Alarm trivial reference baselines.
- Resamples strictly by SUBJECT in Bootstrap 95% CI (never by frame/window).
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score


def extract_contiguous_runs(binary_mask: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
    """Return [start, end) intervals where binary_mask==True for >= min_len consecutive frames."""
    mask = np.asarray(binary_mask, dtype=bool)
    runs: List[Tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def apply_causal_debounce(binary_pred: np.ndarray, min_alarm_frames: int = 5) -> np.ndarray:
    """Strictly causal alarm debounce: alarm activates at frame t iff [t-k+1, ..., t] are all positive."""
    pred = np.asarray(binary_pred, dtype=np.int32)
    if min_alarm_frames <= 1:
        return pred.astype(bool)
    csum = np.cumsum(pred)
    window_sum = csum.copy()
    window_sum[min_alarm_frames:] = csum[min_alarm_frames:] - csum[:-min_alarm_frames]
    return window_sum >= min_alarm_frames


def tune_threshold_on_healthy(
    y_true_h: np.ndarray,
    scores_h: np.ndarray,
    subjects_h: np.ndarray,
) -> float:
    """Tune binary threshold strictly on healthy controls (H01-H10) via Youden's J."""
    y_bin = np.asarray(y_true_h, dtype=int)
    s = np.asarray(scores_h, dtype=np.float64)
    cands = np.unique(np.quantile(s, np.linspace(0.05, 0.98, 120)))
    best_th = float(np.median(s))
    best_j = -1.0
    pos = y_bin == 1
    neg = y_bin == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return best_th
    for th in cands:
        pred = s >= th
        tpr = float(np.mean(pred[pos]))
        tnr = float(np.mean(~pred[neg]))
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j = j
            best_th = float(th)
    return best_th


def compute_sequence_event_stats(
    y_bin_seq: np.ndarray,
    pred_bin_seq: np.ndarray,
    nocomp_mask_seq: np.ndarray,
    min_event_frames: int = 10,
    min_alarm_frames: int = 5,
    fps: float = 30.0,
) -> Dict[str, object]:
    """Compute event detection, pre-active alarm proportion, post-onset latency, FA/min, and NoComp alarm time."""
    true_events = extract_contiguous_runs(y_bin_seq == 1, min_len=min_event_frames)
    alarm_signal = apply_causal_debounce(pred_bin_seq, min_alarm_frames=min_alarm_frames)
    alarm_runs = extract_contiguous_runs(alarm_signal, min_len=1)

    detected = 0
    pre_active = 0
    post_onset_latencies_sec: List[float] = []
    for ev_s, ev_e in true_events:
        alarm_idx = np.where(alarm_signal[ev_s:ev_e])[0]
        if len(alarm_idx) > 0:
            detected += 1
            if bool(alarm_signal[ev_s]):
                # Alarm was already active before/at event onset -> do NOT count as 0.00s latency!
                pre_active += 1
            else:
                post_onset_latencies_sec.append(float(alarm_idx[0] / fps))

    false_alarms = 0
    for al_s, al_e in alarm_runs:
        if np.all(nocomp_mask_seq[al_s:al_e]):
            false_alarms += 1

    nocomp_frames = int(np.sum(nocomp_mask_seq))
    nocomp_alarm_frames = int(np.sum(alarm_signal & nocomp_mask_seq))
    nocomp_minutes = float(nocomp_frames / (fps * 60.0))

    return {
        "n_events": len(true_events),
        "n_detected": detected,
        "n_pre_active": pre_active,
        "false_alarms": false_alarms,
        "nocomp_frames": nocomp_frames,
        "nocomp_alarm_frames": nocomp_alarm_frames,
        "nocomp_minutes": nocomp_minutes,
        "post_onset_latencies_sec": post_onset_latencies_sec,
    }


def evaluate_frame_and_event_pooled(
    seq_records: List[Dict],
    target_class: int,
    threshold: float,
    min_event_frames: int = 10,
    min_alarm_frames: int = 5,
    fps: float = 30.0,
    override_pred_mode: str | None = None,
) -> Dict[str, float]:
    """Compute pooled frame-level and refined event-level metrics over patient sequence dicts.

    Args:
        override_pred_mode: Optional "always_alarm" or "never_alarm" for trivial reference baselines.
    """
    y_all, s_all, p_all = [], [], []
    tot_ev, tot_det, tot_pre, tot_fa = 0, 0, 0, 0
    tot_nc_frames, tot_nc_al_frames = 0, 0
    tot_nc_min = 0.0
    all_post_lats: List[float] = []

    by_subj_ys: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}

    for rec in seq_records:
        y_seq = rec["y_true"]
        s_seq = rec["score"]
        y_bin = (y_seq > 0).astype(int) if target_class == -1 else (y_seq == target_class).astype(int)
        if override_pred_mode == "always_alarm":
            pred_bin = np.ones_like(y_bin)
        elif override_pred_mode == "never_alarm":
            pred_bin = np.zeros_like(y_bin)
        else:
            pred_bin = (s_seq >= threshold).astype(int)
        nocomp_mask = y_seq == 0

        y_all.append(y_bin)
        s_all.append(s_seq)
        p_all.append(pred_bin)

        subj = rec["subject"]
        if subj not in by_subj_ys:
            by_subj_ys[subj] = ([], [])
        by_subj_ys[subj][0].append(y_bin)
        by_subj_ys[subj][1].append(s_seq)

        ev = compute_sequence_event_stats(
            y_bin, pred_bin, nocomp_mask,
            min_event_frames=min_event_frames,
            min_alarm_frames=min_alarm_frames,
            fps=fps,
        )
        tot_ev += ev["n_events"]
        tot_det += ev["n_detected"]
        tot_pre += ev["n_pre_active"]
        tot_fa += ev["false_alarms"]
        tot_nc_frames += ev["nocomp_frames"]
        tot_nc_al_frames += ev["nocomp_alarm_frames"]
        tot_nc_min += ev["nocomp_minutes"]
        all_post_lats.extend(ev["post_onset_latencies_sec"])

    y_cat = np.concatenate(y_all)
    s_cat = np.concatenate(s_all)
    p_cat = np.concatenate(p_all)

    # Per-patient median AUC across patients who actually have positive frames
    per_pat_aucs = []
    pos_patients = 0
    for subj, (yl, sl) in by_subj_ys.items():
        yc = np.concatenate(yl)
        sc = np.concatenate(sl)
        if np.any(yc == 1):
            pos_patients += 1
            if np.any(yc == 0) and override_pred_mode is None:
                per_pat_aucs.append(float(roc_auc_score(yc, sc)))

    has_both = len(np.unique(y_cat)) == 2
    if override_pred_mode is not None:
        auc = 0.5
        pr_auc = float(np.mean(y_cat))
        med_pat_auc = 0.5
    else:
        auc = float(roc_auc_score(y_cat, s_cat)) if has_both else float("nan")
        pr_auc = float(average_precision_score(y_cat, s_cat)) if has_both else float("nan")
        med_pat_auc = float(np.median(per_pat_aucs)) if len(per_pat_aucs) > 0 else float("nan")

    f1 = float(f1_score(y_cat, p_cat, zero_division=0)) if np.any(y_cat == 1) else float("nan")
    sens = float(recall_score(y_cat, p_cat, zero_division=0)) if np.any(y_cat == 1) else float("nan")
    spec = float(np.mean(p_cat[y_cat == 0] == 0)) if np.any(y_cat == 0) else float("nan")
    ev_rate = float(tot_det / tot_ev) if tot_ev > 0 else float("nan")
    pre_active_pct = float(100.0 * tot_pre / tot_det) if tot_det > 0 else float("nan")
    fa_per_min = float(tot_fa / tot_nc_min) if tot_nc_min > 1e-6 else float("nan")
    nc_alarm_pct = float(100.0 * tot_nc_al_frames / tot_nc_frames) if tot_nc_frames > 0 else float("nan")
    med_post_lat = float(np.median(all_post_lats)) if len(all_post_lats) > 0 else float("nan")

    return {
        "Pos_Patients": float(pos_patients),
        "Frame_AUC": auc,
        "Median_Pat_AUC": med_pat_auc,
        "Frame_PRAUC": pr_auc,
        "Frame_F1": f1,
        "Frame_Sens": sens,
        "Frame_Spec": spec,
        "Events_N": float(tot_ev),
        "Event_DetRate": ev_rate,
        "PreActive_pct": pre_active_pct,
        "PostOnset_Latency_s": med_post_lat,
        "FA_per_min": fa_per_min,
        "NoComp_Alarm_Time_pct": nc_alarm_pct,
    }


def subject_bootstrap_ci(
    seq_records: List[Dict],
    target_class: int,
    threshold: float,
    min_event_frames: int = 10,
    min_alarm_frames: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute point estimates and 95% CI via SUBJECT-CLUSTERED bootstrap (resampling subjects)."""
    point = evaluate_frame_and_event_pooled(
        seq_records, target_class, threshold, min_event_frames, min_alarm_frames
    )
    by_subj: Dict[str, List[Dict]] = {}
    for rec in seq_records:
        by_subj.setdefault(rec["subject"], []).append(rec)
    subj_list = sorted(by_subj.keys())
    n_subj = len(subj_list)

    rng = np.random.default_rng(seed)
    boot_vals: Dict[str, List[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        sampled_subjs = rng.choice(subj_list, size=n_subj, replace=True)
        boot_recs: List[Dict] = []
        for s in sampled_subjs:
            boot_recs.extend(by_subj[s])
        m = evaluate_frame_and_event_pooled(
            boot_recs, target_class, threshold, min_event_frames, min_alarm_frames
        )
        for k, v in m.items():
            if np.isfinite(v):
                boot_vals[k].append(v)

    summary: Dict[str, Tuple[float, float, float]] = {}
    for k, pt in point.items():
        vals = boot_vals[k]
        if len(vals) >= 20 and np.isfinite(pt):
            lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        else:
            lo, hi = float("nan"), float("nan")
        summary[k] = (pt, lo, hi)
    return summary


def paired_subject_bootstrap_delta(
    recs_a: List[Dict],
    recs_b: List[Dict],
    target_class: int,
    th_a: float,
    th_b: float,
    min_event_frames: int = 10,
    min_alarm_frames: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Paired subject-clustered bootstrap CI for (B - A)."""
    pt_a = evaluate_frame_and_event_pooled(recs_a, target_class, th_a, min_event_frames, min_alarm_frames)
    pt_b = evaluate_frame_and_event_pooled(recs_b, target_class, th_b, min_event_frames, min_alarm_frames)

    by_a: Dict[str, List[Dict]] = {}
    by_b: Dict[str, List[Dict]] = {}
    for r in recs_a:
        by_a.setdefault(r["subject"], []).append(r)
    for r in recs_b:
        by_b.setdefault(r["subject"], []).append(r)
    subj_list = sorted(by_a.keys())
    n_subj = len(subj_list)

    rng = np.random.default_rng(seed)
    deltas: Dict[str, List[float]] = {k: [] for k in pt_a}
    for _ in range(n_boot):
        sampled = rng.choice(subj_list, size=n_subj, replace=True)
        ra, rb = [], []
        for s in sampled:
            ra.extend(by_a[s])
            rb.extend(by_b[s])
        ma = evaluate_frame_and_event_pooled(ra, target_class, th_a, min_event_frames, min_alarm_frames)
        mb = evaluate_frame_and_event_pooled(rb, target_class, th_b, min_event_frames, min_alarm_frames)
        for k in deltas:
            if np.isfinite(ma[k]) and np.isfinite(mb[k]):
                deltas[k].append(mb[k] - ma[k])

    out: Dict[str, Tuple[float, float, float]] = {}
    for k in pt_a:
        d_pt = pt_b[k] - pt_a[k] if (np.isfinite(pt_a[k]) and np.isfinite(pt_b[k])) else float("nan")
        vals = deltas[k]
        if len(vals) >= 20 and np.isfinite(d_pt):
            lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        else:
            lo, hi = float("nan"), float("nan")
        out[k] = (d_pt, lo, hi)
    return out


def per_patient_table(
    seq_records: List[Dict],
    target_class: int,
    threshold: float,
    min_event_frames: int = 10,
    min_alarm_frames: int = 5,
) -> pd.DataFrame:
    """Produce mandatory per-patient breakdown table (P01-P09 individually)."""
    by_subj: Dict[str, List[Dict]] = {}
    for r in seq_records:
        by_subj.setdefault(r["subject"], []).append(r)

    rows = []
    for subj in sorted(by_subj.keys()):
        recs = by_subj[subj]
        y_cat = np.concatenate([r["y_true"] for r in recs])
        pos_frames = int(np.sum(y_cat > 0)) if target_class == -1 else int(np.sum(y_cat == target_class))
        m = evaluate_frame_and_event_pooled(recs, target_class, threshold, min_event_frames, min_alarm_frames)
        rows.append(
            {
                "Patient": subj,
                "Total_Frames": int(len(y_cat)),
                "Pos_Frames": pos_frames,
                **{k: (round(v, 3) if np.isfinite(v) else np.nan) for k, v in m.items()},
            }
        )
    return pd.DataFrame(rows)
