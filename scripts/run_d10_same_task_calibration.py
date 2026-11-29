"""Locked Deviation D10: Same-Task Single-Clip Calibration Sensitivity on TRSP.

Strictly implements ANALYSIS_PLAN.md v1.6, Section 7 (locked in Git commit 43b883b
prior to writing or executing this script).

Key Locked Rules:
- Cohort: TRSP stroke patients P01-P09, identical preprocessing/indicators/debounce as D9.
- Task families:
    * Sd2Sd: condition starts with 'Rch_Sd2Sd_Bck' -> D10-Sd2Sd (primary D10; TrRot), >=2 seqs
    * Fwr:   condition starts with 'Rch_Fwr_Bck'   -> D10-Fwr (secondary; ShElev, LnFwr), >=2 seqs
- Eligibility table written to outputs/tables/d10_eligibility.csv BEFORE any calibration runs.
- Split rule: alphabetical by condition within patient & task family; CAL = seq[0], EVAL = seq[1:].
- Strategies: C0 (healthy locked), C1-free Q95 (post-baseline t>=30 NoComp), C1-floor Q95 = max(C0, C1-free Q95).
- Inference: subject-clustered Bootstrap (B=1000, seed=42) ONLY if >=5 eligible patients have >=1 EVAL event;
  otherwise descriptive only without CIs.
- Outputs:
    * outputs/tables/d10_eligibility.csv
    * outputs/tables/d10_same_task_per_patient.csv
    * outputs/tables/d10_same_task_pooled.csv
    * D10 entries added to outputs/tables/manuscript_verified_numbers.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.loaders import TRSPSequence, load_trsp_sequences
from src.evaluation.event_metrics import compute_sequence_event_stats, extract_contiguous_runs
from src.features.causal_biomechanics import compute_causal_indicators

D10_LOCK_COMMIT = "43b883b"
FPS = 30.0
BASELINE_FRAMES = 30
MIN_EVENT_FRAMES = 10
MIN_ALARM_FRAMES = 5
N_BOOT = 1000
BOOT_SEED = 42

CLASS_SPECS = {
    "ShElev": (1, "shelev_cal", "ShElev_cal"),
    "TrRot": (2, "trrot_cal", "TrRot_cal"),
    "LnFwr": (3, "lnfwr_cal", "LnFwr_cal"),
}

TASK_FAMILIES = [
    ("Sd2Sd", "Rch_Sd2Sd_Bck", ["TrRot"]),
    ("Fwr", "Rch_Fwr_Bck", ["ShElev", "LnFwr"]),
]


def _compute_subject_stats(
    eval_records: List[Dict],
    target_class: int,
    th_by_subject: Dict[str, float],
) -> Dict[str, Dict[str, object]]:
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
            y_bin,
            pred_bin,
            nocomp_mask,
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


def _aggregate_stats(stats: Dict[str, Dict[str, object]], subjs: List[str]) -> Dict[str, float]:
    tp = fp = fn = tot_ev = tot_det = tot_fa = tot_nc_f = tot_nc_al = 0
    tot_nc_min = 0.0
    for s in subjs:
        st = stats[s]
        tp += st["tp"]
        fp += st["fp"]
        fn += st["fn"]
        tot_ev += st["ev"]
        tot_det += st["det"]
        tot_fa += st["fa"]
        tot_nc_f += st["nc_f"]
        tot_nc_al += st["nc_al_f"]
        tot_nc_min += st["nc_min"]
    denom_f1 = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom_f1) if (tot_ev > 0 or (tp + fn) > 0) and denom_f1 > 0 else (0.0 if (tp + fn) > 0 else np.nan)
    det_rate = (tot_det / tot_ev) if tot_ev > 0 else np.nan
    nc_pct = (100.0 * tot_nc_al / tot_nc_f) if tot_nc_f > 0 else np.nan
    fa_min = (tot_fa / tot_nc_min) if tot_nc_min > 0 else np.nan
    tradeoff = (det_rate - nc_pct / 100.0) if (np.isfinite(det_rate) and np.isfinite(nc_pct)) else np.nan
    return {
        "n_events": int(tot_ev),
        "n_detected": int(tot_det),
        "Event_DetRate": float(det_rate) if np.isfinite(det_rate) else np.nan,
        "NoComp_Alarm_Time_pct": float(nc_pct) if np.isfinite(nc_pct) else np.nan,
        "FA_per_min": float(fa_min) if np.isfinite(fa_min) else np.nan,
        "Frame_F1": float(f1) if np.isfinite(f1) else np.nan,
        "Tradeoff_Index": float(tradeoff) if np.isfinite(tradeoff) else np.nan,
    }


def _bootstrap_paired(
    stats_a: Dict[str, Dict[str, object]],
    stats_b: Dict[str, Dict[str, object]],
    subjs: List[str],
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(BOOT_SEED)
    metrics = ["NoComp_Alarm_Time_pct", "FA_per_min", "Event_DetRate", "Frame_F1", "Tradeoff_Index"]
    draws_a = {m: [] for m in metrics}
    draws_d = {m: [] for m in metrics}
    n = len(subjs)
    for _ in range(N_BOOT):
        sample = [subjs[i] for i in rng.integers(0, n, size=n)]
        agg_a = _aggregate_stats(stats_a, sample)
        agg_b = _aggregate_stats(stats_b, sample)
        for m in metrics:
            va, vb = agg_a[m], agg_b[m]
            if np.isfinite(va):
                draws_a[m].append(va)
            if np.isfinite(va) and np.isfinite(vb):
                draws_d[m].append(va - vb)
    out = {}
    for m in metrics:
        out[f"{m}_ci"] = (
            (float(np.percentile(draws_a[m], 2.5)), float(np.percentile(draws_a[m], 97.5)))
            if len(draws_a[m]) >= 20
            else (np.nan, np.nan)
        )
        out[f"delta_{m}_ci"] = (
            (float(np.percentile(draws_d[m], 2.5)), float(np.percentile(draws_d[m], 97.5)))
            if len(draws_d[m]) >= 20
            else (np.nan, np.nan)
        )
    return out


def main() -> None:
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    with open(tables_dir / "locked_trsp_params.json") as f:
        locked_params = json.load(f)
    c0_thresholds = locked_params["healthy_thresholds"]

    # Load all TRSP patient sequences
    all_seqs = load_trsp_sequences(PROJECT_ROOT / "data" / "raw" / "trsp")
    p_seqs = [s for s in all_seqs if s.cohort == "stroke_patient"]
    patients = sorted({s.subject for s in p_seqs})
    assert patients == [f"P0{i}" for i in range(1, 10)], f"Unexpected patients: {patients}"

    # Precompute causal indicators identically to D9
    ind_by_seq: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    for s in p_seqs:
        ind_by_seq[(s.subject, s.condition)] = compute_causal_indicators(s.coords, baseline_frames=BASELINE_FRAMES)

    # =========================================================================
    # STEP 1: Build and WRITE Eligibility Table BEFORE running any calibration
    # =========================================================================
    elig_rows = []
    splits_by_family: Dict[str, Dict[str, Tuple[TRSPSequence, List[TRSPSequence]]]] = {
        "Sd2Sd": {},
        "Fwr": {},
    }

    for fam_name, prefix, _ in TASK_FAMILIES:
        for subj in patients:
            fam_seqs = sorted(
                [s for s in p_seqs if s.subject == subj and s.condition.startswith(prefix)],
                key=lambda s: s.condition,
            )
            eligible = len(fam_seqs) >= 2
            seq_list_str = "; ".join(s.condition for s in fam_seqs)
            if eligible:
                cal_seq = fam_seqs[0]
                eval_seqs = fam_seqs[1:]
                # Strict disjointness check
                assert cal_seq.condition not in {e.condition for e in eval_seqs}
                splits_by_family[fam_name][subj] = (cal_seq, eval_seqs)

                cal_post_nc = int(np.sum(cal_seq.labels[BASELINE_FRAMES:] == 0))
                eval_frames = int(sum(len(e.labels) for e in eval_seqs))
                eval_nc_f = int(sum(int(np.sum(e.labels == 0)) for e in eval_seqs))
                ev_counts = {}
                for cname, (cid, _, _) in CLASS_SPECS.items():
                    ev_counts[cname] = sum(
                        len(extract_contiguous_runs(e.labels == cid, min_len=MIN_EVENT_FRAMES))
                        for e in eval_seqs
                    )
                elig_rows.append(
                    {
                        "Patient": subj,
                        "Task_Family": fam_name,
                        "Eligible": True,
                        "N_Family_Seqs": len(fam_seqs),
                        "Sequence_List": seq_list_str,
                        "CAL_Sequence": cal_seq.condition,
                        "EVAL_Sequences": "; ".join(e.condition for e in eval_seqs),
                        "CAL_PostBaseline_NoComp_Frames": cal_post_nc,
                        "CAL_PostBaseline_NoComp_Sec": round(cal_post_nc / FPS, 2),
                        "EVAL_Frames": eval_frames,
                        "EVAL_NoComp_Sec": round(eval_nc_f / FPS, 2),
                        "EVAL_TrRot_Events": ev_counts["TrRot"],
                        "EVAL_ShElev_Events": ev_counts["ShElev"],
                        "EVAL_LnFwr_Events": ev_counts["LnFwr"],
                    }
                )
            else:
                elig_rows.append(
                    {
                        "Patient": subj,
                        "Task_Family": fam_name,
                        "Eligible": False,
                        "N_Family_Seqs": len(fam_seqs),
                        "Sequence_List": seq_list_str,
                        "CAL_Sequence": "",
                        "EVAL_Sequences": "",
                        "CAL_PostBaseline_NoComp_Frames": 0,
                        "CAL_PostBaseline_NoComp_Sec": 0.0,
                        "EVAL_Frames": 0,
                        "EVAL_NoComp_Sec": 0.0,
                        "EVAL_TrRot_Events": 0,
                        "EVAL_ShElev_Events": 0,
                        "EVAL_LnFwr_Events": 0,
                    }
                )

    elig_df = pd.DataFrame(elig_rows)
    elig_path = tables_dir / "d10_eligibility.csv"
    elig_df.to_csv(elig_path, index=False)
    print(f"[D10 Step 1] Wrote eligibility table BEFORE calibration: {elig_path}")
    print(elig_df.to_string(index=False))

    # =========================================================================
    # STEP 2: Run Same-Task Calibration (C0, C1-free Q95, C1-floor Q95)
    # =========================================================================
    per_patient_rows = []
    pooled_rows = []
    json_summary: Dict[str, object] = {
        "lock_commit": D10_LOCK_COMMIT,
        "eligibility_summary": {},
        "pooled_results": {},
        "interpretation": {},
    }

    for fam_name, _, indicators in TASK_FAMILIES:
        fam_splits = splits_by_family[fam_name]
        elig_subjs = sorted(fam_splits.keys())
        json_summary["eligibility_summary"][fam_name] = {
            "n_eligible_patients": len(elig_subjs),
            "eligible_patients": elig_subjs,
            "excluded_patients": [p for p in patients if p not in elig_subjs],
        }

        for cname in indicators:
            cid, ind_key, th_key = CLASS_SPECS[cname]
            c0_th = float(c0_thresholds[th_key])

            # Build EVAL records & patient thresholds strictly within eligible same-task family
            eval_records = []
            th_c0: Dict[str, float] = {}
            th_c1_free: Dict[str, float] = {}
            th_c1_floor: Dict[str, float] = {}

            for subj in elig_subjs:
                cal_seq, eval_seqs = fam_splits[subj]
                cal_scores = ind_by_seq[(subj, cal_seq.condition)][ind_key]
                cal_post_labels = cal_seq.labels[BASELINE_FRAMES:]
                cal_post_scores = cal_scores[BASELINE_FRAMES:]
                cal_nc_scores = cal_post_scores[cal_post_labels == 0]
                assert len(cal_nc_scores) > 0, f"No post-baseline NoComp frames for {subj} {fam_name}"

                q95 = float(np.percentile(cal_nc_scores, 95))
                th_c0[subj] = c0_th
                th_c1_free[subj] = q95
                th_c1_floor[subj] = max(c0_th, q95)

                for e in eval_seqs:
                    eval_records.append(
                        {
                            "subject": subj,
                            "condition": e.condition,
                            "y_true": e.labels,
                            "score": ind_by_seq[(subj, e.condition)][ind_key],
                        }
                    )

            stats_c0 = _compute_subject_stats(eval_records, cid, th_c0)
            stats_free = _compute_subject_stats(eval_records, cid, th_c1_free)
            stats_floor = _compute_subject_stats(eval_records, cid, th_c1_floor)

            pos_elig_subjs = [s for s in elig_subjs if stats_c0[s]["ev"] > 0]
            use_bootstrap = len(pos_elig_subjs) >= 5
            tot_eval_events = int(sum(stats_c0[s]["ev"] for s in elig_subjs))

            # Per-patient rows
            pos_improved_count = 0
            for subj in elig_subjs:
                cal_seq, eval_seqs = fam_splits[subj]
                cal_nc_sec = round(float(np.sum(cal_seq.labels[BASELINE_FRAMES:] == 0)) / FPS, 2)
                m0 = _aggregate_stats(stats_c0, [subj])
                mf = _aggregate_stats(stats_free, [subj])
                mfl = _aggregate_stats(stats_floor, [subj])

                is_pos = m0["n_events"] > 0
                d_nc_free = mf["NoComp_Alarm_Time_pct"] - m0["NoComp_Alarm_Time_pct"]
                d_det_free = (mf["Event_DetRate"] - m0["Event_DetRate"]) if is_pos else np.nan
                d_f1_free = (mf["Frame_F1"] - m0["Frame_F1"]) if is_pos else np.nan
                improved_rule = bool(is_pos and (d_nc_free < 0) and (d_det_free >= 0))
                if improved_rule:
                    pos_improved_count += 1

                per_patient_rows.append(
                    {
                        "Analysis": f"D10-{fam_name}",
                        "Indicator": cname,
                        "Patient": subj,
                        "CAL_Seq": cal_seq.condition,
                        "CAL_NoComp_Sec": cal_nc_sec,
                        "EVAL_Seqs": "; ".join(e.condition for e in eval_seqs),
                        "EVAL_Events": m0["n_events"],
                        "C0_Th": round(th_c0[subj], 4),
                        "C1free_Th": round(th_c1_free[subj], 4),
                        "C1floor_Th": round(th_c1_floor[subj], 4),
                        "C0_NoComp_pct": round(m0["NoComp_Alarm_Time_pct"], 2),
                        "C1free_NoComp_pct": round(mf["NoComp_Alarm_Time_pct"], 2),
                        "C1floor_NoComp_pct": round(mfl["NoComp_Alarm_Time_pct"], 2),
                        "C0_FA_min": round(m0["FA_per_min"], 2),
                        "C1free_FA_min": round(mf["FA_per_min"], 2),
                        "C1floor_FA_min": round(mfl["FA_per_min"], 2),
                        "C0_Det": round(m0["Event_DetRate"], 4) if is_pos else np.nan,
                        "C1free_Det": round(mf["Event_DetRate"], 4) if is_pos else np.nan,
                        "C1floor_Det": round(mfl["Event_DetRate"], 4) if is_pos else np.nan,
                        "C0_F1": round(m0["Frame_F1"], 4) if is_pos else np.nan,
                        "C1free_F1": round(mf["Frame_F1"], 4) if is_pos else np.nan,
                        "C1floor_F1": round(mfl["Frame_F1"], 4) if is_pos else np.nan,
                        "Delta_C1free_NoComp_pct": round(d_nc_free, 2),
                        "Delta_C1free_Det": round(d_det_free, 4) if is_pos else np.nan,
                        "Delta_C1free_F1": round(d_f1_free, 4) if is_pos else np.nan,
                        "C1free_Reduces_NoComp_Without_Loss_Det": improved_rule if is_pos else None,
                    }
                )

            # Pooled metrics across all eligible patients
            p0 = _aggregate_stats(stats_c0, elig_subjs)
            pf = _aggregate_stats(stats_free, elig_subjs)
            pfl = _aggregate_stats(stats_floor, elig_subjs)

            boot_free = _bootstrap_paired(stats_free, stats_c0, elig_subjs) if use_bootstrap else None
            boot_floor = _bootstrap_paired(stats_floor, stats_c0, elig_subjs) if use_bootstrap else None
            boot_c0 = _bootstrap_paired(stats_c0, stats_c0, elig_subjs) if use_bootstrap else None

            def _fmt_ci(val: float, ci_pair: Tuple[float, float] | None, dec: int = 3, is_pct: bool = False) -> str:
                if not np.isfinite(val):
                    return "NA"
                s_val = f"{val:.1f}%" if is_pct else f"{val:.{dec}f}"
                if ci_pair is None or not (np.isfinite(ci_pair[0]) and np.isfinite(ci_pair[1])):
                    return s_val
                if is_pct:
                    return f"{s_val} ({ci_pair[0]:.1f}%–{ci_pair[1]:.1f}%)"
                return f"{s_val} ({ci_pair[0]:.{dec}f}–{ci_pair[1]:.{dec}f})"

            for strat_name, agg, th_dict, bdict, ref_agg in [
                ("C0", p0, th_c0, boot_c0, None),
                ("C1-free(Q95)", pf, th_c1_free, boot_free, p0),
                ("C1-floor(Q95)", pfl, th_c1_floor, boot_floor, p0),
            ]:
                ths = [th_dict[s] for s in elig_subjs]
                d_nc = (agg["NoComp_Alarm_Time_pct"] - ref_agg["NoComp_Alarm_Time_pct"]) if ref_agg else np.nan
                d_fa = (agg["FA_per_min"] - ref_agg["FA_per_min"]) if ref_agg else np.nan
                d_det = (agg["Event_DetRate"] - ref_agg["Event_DetRate"]) if ref_agg else np.nan
                d_f1 = (agg["Frame_F1"] - ref_agg["Frame_F1"]) if ref_agg else np.nan
                d_ti = (agg["Tradeoff_Index"] - ref_agg["Tradeoff_Index"]) if ref_agg else np.nan

                pooled_rows.append(
                    {
                        "Analysis": f"D10-{fam_name}",
                        "Indicator": cname,
                        "Strategy": strat_name,
                        "N_Elig_Patients": len(elig_subjs),
                        "N_Pos_Elig_Patients": len(pos_elig_subjs),
                        "EVAL_Events": tot_eval_events,
                        "Inference_Mode": "Bootstrap_B1000" if use_bootstrap else "Descriptive_Only_NoCI",
                        "Median_Th": round(float(np.median(ths)), 4),
                        "IQR_Th": f"{np.percentile(ths, 25):.4f}–{np.percentile(ths, 75):.4f}",
                        "NoComp_Alarm_pct": round(agg["NoComp_Alarm_Time_pct"], 2),
                        "NoComp_Alarm_95CI": _fmt_ci(agg["NoComp_Alarm_Time_pct"], bdict["NoComp_Alarm_Time_pct_ci"] if bdict else None, is_pct=True),
                        "FA_per_min": round(agg["FA_per_min"], 2),
                        "Event_DetRate": round(agg["Event_DetRate"], 4) if np.isfinite(agg["Event_DetRate"]) else np.nan,
                        "Event_DetRate_95CI": _fmt_ci(agg["Event_DetRate"], bdict["Event_DetRate_ci"] if bdict else None, dec=3),
                        "Frame_F1": round(agg["Frame_F1"], 4) if np.isfinite(agg["Frame_F1"]) else np.nan,
                        "Frame_F1_95CI": _fmt_ci(agg["Frame_F1"], bdict["Frame_F1_ci"] if bdict else None, dec=3),
                        "Tradeoff_Index": round(agg["Tradeoff_Index"], 4) if np.isfinite(agg["Tradeoff_Index"]) else np.nan,
                        "Delta_NoComp_pct": round(d_nc, 2) if np.isfinite(d_nc) else np.nan,
                        "Delta_NoComp_95CI": _fmt_ci(d_nc, bdict["delta_NoComp_Alarm_Time_pct_ci"] if (bdict and ref_agg) else None, is_pct=True) if ref_agg else "Reference",
                        "Delta_FA_min": round(d_fa, 2) if np.isfinite(d_fa) else np.nan,
                        "Delta_Det": round(d_det, 4) if np.isfinite(d_det) else np.nan,
                        "Delta_Det_95CI": _fmt_ci(d_det, bdict["delta_Event_DetRate_ci"] if (bdict and ref_agg) else None, dec=3) if ref_agg else "Reference",
                        "Delta_F1": round(d_f1, 4) if np.isfinite(d_f1) else np.nan,
                        "Delta_F1_95CI": _fmt_ci(d_f1, bdict["delta_Frame_F1_ci"] if (bdict and ref_agg) else None, dec=3) if ref_agg else "Reference",
                        "Delta_Tradeoff": round(d_ti, 4) if np.isfinite(d_ti) else np.nan,
                    }
                )

            key_str = f"D10_{fam_name}_{cname}"
            json_summary["pooled_results"][key_str] = {
                "n_eligible_patients": len(elig_subjs),
                "n_positive_eligible_patients": len(pos_elig_subjs),
                "positive_eligible_patients": pos_elig_subjs,
                "eval_events": tot_eval_events,
                "inference_mode": "Bootstrap_B1000" if use_bootstrap else "Descriptive_Only_NoCI",
                "c0": {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in p0.items()},
                "c1_free_q95": {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in pf.items()},
                "c1_floor_q95": {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in pfl.items()},
                "delta_c1_free_minus_c0": {
                    "NoComp_Alarm_Time_pct": round(pf["NoComp_Alarm_Time_pct"] - p0["NoComp_Alarm_Time_pct"], 2),
                    "Event_DetRate": round(pf["Event_DetRate"] - p0["Event_DetRate"], 4) if np.isfinite(pf["Event_DetRate"]) else None,
                    "Frame_F1": round(pf["Frame_F1"] - p0["Frame_F1"], 4) if np.isfinite(pf["Frame_F1"]) else None,
                    "Tradeoff_Index": round(pf["Tradeoff_Index"] - p0["Tradeoff_Index"], 4) if np.isfinite(pf["Tradeoff_Index"]) else None,
                },
                "delta_c1_floor_minus_c0": {
                    "NoComp_Alarm_Time_pct": round(pfl["NoComp_Alarm_Time_pct"] - p0["NoComp_Alarm_Time_pct"], 2),
                    "Event_DetRate": round(pfl["Event_DetRate"] - p0["Event_DetRate"], 4) if np.isfinite(pfl["Event_DetRate"]) else None,
                    "Frame_F1": round(pfl["Frame_F1"] - p0["Frame_F1"], 4) if np.isfinite(pfl["Frame_F1"]) else None,
                    "Tradeoff_Index": round(pfl["Tradeoff_Index"] - p0["Tradeoff_Index"], 4) if np.isfinite(pfl["Tradeoff_Index"]) else None,
                },
                "pos_patients_improved_nocomp_without_loss_det": f"{pos_improved_count}/{len(pos_elig_subjs)}",
            }

            if fam_name == "Sd2Sd" and cname == "TrRot":
                majority_met = (len(pos_elig_subjs) > 0) and (pos_improved_count > len(pos_elig_subjs) / 2.0)
                json_summary["interpretation"] = {
                    "primary_indicator": "TrRot (D10-Sd2Sd)",
                    "n_positive_eligible_patients": len(pos_elig_subjs),
                    "n_improved_nocomp_without_det_loss": pos_improved_count,
                    "majority_threshold_met": majority_met,
                    "fixed_rule_outcome": (
                        "CANDIDATE_REMEDY_NARROW_D9"
                        if majority_met
                        else "D9_NULL_RESULT_ALSO_HELD_UNDER_TASK_MATCHED_CALIBRATION"
                    ),
                }

    per_pat_df = pd.DataFrame(per_patient_rows)
    pooled_df = pd.DataFrame(pooled_rows)

    per_pat_path = tables_dir / "d10_same_task_per_patient.csv"
    pooled_path = tables_dir / "d10_same_task_pooled.csv"
    per_pat_df.to_csv(per_pat_path, index=False)
    pooled_df.to_csv(pooled_path, index=False)

    # Append D10 entries to outputs/tables/manuscript_verified_numbers.json
    ver_path = tables_dir / "manuscript_verified_numbers.json"
    with open(ver_path) as f:
        ver_json = json.load(f)
    ver_json["d10_same_task_calibration"] = json_summary
    with open(ver_path, "w") as f:
        json.dump(ver_json, f, indent=2)

    print("\n=== D10 Per-Patient Results ===")
    print(per_pat_df.to_string(index=False))
    print("\n=== D10 Pooled Results ===")
    print(pooled_df.to_string(index=False))
    print("\n=== D10 Fixed Pre-Specified Interpretation Rule ===")
    print(json.dumps(json_summary["interpretation"], indent=2))
    print(f"\n[Done] Wrote {elig_path.name}, {per_pat_path.name}, {pooled_path.name}, and updated {ver_path.name}")


if __name__ == "__main__":
    main()
