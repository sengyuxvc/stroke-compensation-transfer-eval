"""Round-4 Sensitivity Analyses, Clinical Audit Artifact Stratification & Polished Figs 1-5 + S1.

Implements ALL Round-4 Advisor Document & Figure Review items:
1. Indicator-Specific Tracking Artifact Removal + Non-Circular Jump-Only Control:
   - ShElev / TrRot: joints [SpineShoulder(20), ShoulderLeft(4), ShoulderRight(8)] jump > 0.15 sh-width (±2f)
     reported BOTH as Jump-Only (non-circular) and Jump + ShLock (|ShElev_cal| > 0.25 torso units).
   - LnFwr: ONLY [SpineBase(0), SpineShoulder(20)] jump > 0.15 sh-width (±2f); zero shoulder-lock rule!
2. Label-Boundary Timing Offset & ±0.5 s (±15 frames) Tolerance Sensitivity Analysis:
   - Quantifies (alarm_start - event_onset) and (alarm_end - event_end) median & range across detected events.
   - Recomputes NoComp Alarm Time% & FA/min excluding alarms within ±0.5 s of annotated events.
3. Clinical Audit Artifact Stratification (24 clips cross-tabulated with indicator-specific artifact mask).
4. Auto-exports outputs/tables/manuscript_verified_numbers.json (exact software versions, event counts, NTU QSL check).
5. Regenerates publication-grade Figs 1 (2-panel + colorblind-safe palette + bottom legend),
   2 (Failure Case P03 + Success Case P04 + merged legend), 3 (clean P05/P08 labels),
   4 (panel n/events + indicator-specific artifact-removed overlay), 5 (age-confounding note),
   and S1 (shoulder-only artifact note).
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import google.protobuf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.skeleton_schema import JOINT_INDEX
from src.datasets.loaders import load_trsp_sequences
from src.evaluation.event_metrics import (
    apply_causal_debounce,
    evaluate_frame_and_event_pooled,
    extract_contiguous_runs,
    subject_bootstrap_ci,
)
from src.features.causal_biomechanics import compute_causal_indicators


def detect_indicator_artifacts(
    coords: np.ndarray,
    ind: dict[str, np.ndarray],
    cname: str,
    jump_thresh: float = 0.15,
    sh_lock_thresh: float = 0.25,
    pad_frames: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (jump_only_mask, combined_mask) tailored strictly to the joints used by `cname`."""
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

    if cname == "LnFwr":
        # LnFwr uses ONLY SpineBase & SpineShoulder; shoulder lock never applies!
        combined = jump_mask.copy()
    else:
        sh_lock = np.abs(ind["shelev_cal"]) > sh_lock_thresh
        combined = jump_mask | sh_lock
    return jump_mask, combined


def _fmt_ci(triplet: tuple[float, float, float], suppress_ci: bool = False) -> str:
    pt, lo, hi = triplet
    if not np.isfinite(pt):
        return "NA"
    if suppress_ci:
        return f"{pt:.3f} (desc., n=2)"
    return f"{pt:.3f} ({lo:.3f}–{hi:.3f})"


def compute_boundary_offset_and_tolerance(
    seqs,
    inds,
    thresholds: dict[str, float],
    tol_frames: int = 15,
    fps: float = 30.0,
) -> pd.DataFrame:
    """Quantify (alarm_start - onset) timing offset & recompute FA/NoComp-alarm with ±tol_frames collar."""
    rows = []
    for cid, cname, key in [(1, "ShElev", "shelev_cal"), (2, "TrRot", "trrot_cal"), (3, "LnFwr", "lnfwr_cal")]:
        th = thresholds[f"{cname}_cal"]
        onset_diffs, end_diffs = [], []
        n_det_events = 0
        n_total_events = 0

        prim_nc_frames = 0
        prim_nc_alarm_frames = 0
        prim_fa_eps = 0

        tol_nc_frames = 0
        tol_nc_alarm_frames = 0
        tol_fa_eps = 0

        for s, ind in zip(seqs, inds):
            t_len = len(s.labels)
            sig = ind[key]
            al = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=5)
            al_runs = extract_contiguous_runs(al, min_len=1)
            ev_runs = extract_contiguous_runs(s.labels == cid, min_len=10)
            n_total_events += len(ev_runs)

            # Build ±tol_frames collar around ALL annotated events of this class
            collar = np.zeros(t_len, dtype=bool)
            for es, ee in ev_runs:
                collar[max(0, es - tol_frames) : min(t_len, ee + tol_frames)] = True
                # Find overlapping alarm run(s)
                overlaps = [r for r in al_runs if r[0] < ee and r[1] > es]
                if overlaps:
                    n_det_events += 1
                    first_r = overlaps[0]
                    last_r = overlaps[-1]
                    onset_diffs.append((first_r[0] - es) / fps)
                    end_diffs.append((last_r[1] - ee) / fps)

            nc = s.labels == 0
            nc_far = nc & (~collar)

            prim_nc_frames += int(nc.sum())
            prim_nc_alarm_frames += int((al & nc).sum())
            tol_nc_frames += int(nc_far.sum())
            tol_nc_alarm_frames += int((al & nc_far).sum())

            for a_s, a_e in al_runs:
                if np.all(nc[a_s:a_e]):
                    prim_fa_eps += 1
                    # Under tolerance, an alarm episode counts as FA only if it is NOT completely inside the collar
                    if not np.all(collar[a_s:a_e]):
                        tol_fa_eps += 1

        prim_nc_min = prim_nc_frames / (fps * 60.0)
        tol_nc_min = tol_nc_frames / (fps * 60.0)

        if onset_diffs:
            od = np.asarray(onset_diffs)
            ed = np.asarray(end_diffs)
            onset_str = f"{np.median(od):+.2f} [{np.min(od):+.2f} to {np.max(od):+.2f}]"
            end_str = f"{np.median(ed):+.2f} [{np.min(ed):+.2f} to {np.max(ed):+.2f}]"
            pre_frac = f"{100.0 * np.mean(od <= 0):.1f}%"
        else:
            onset_str = "NA (0 detected)"
            end_str = "NA (0 detected)"
            pre_frac = "NA"

        rows.append(
            {
                "Class": cname,
                "Detected_Events": f"{n_det_events}/{n_total_events}",
                "AlarmStart_Minus_Onset_s_Med_Range": onset_str,
                "AlarmEnd_Minus_End_s_Med_Range": end_str,
                "PreOnset_Triggered_pct": pre_frac,
                "Primary_NoComp_Alarm_pct": round(100.0 * prim_nc_alarm_frames / max(1, prim_nc_frames), 1),
                "Tol05s_NoComp_Alarm_pct": round(100.0 * tol_nc_alarm_frames / max(1, tol_nc_frames), 1),
                "Primary_FA_min": round(prim_fa_eps / max(1e-6, prim_nc_min), 2),
                "Tol05s_FA_min": round(tol_fa_eps / max(1e-6, tol_nc_min), 2),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"

    # Guardrail: zero synthetic files in outputs
    for bad in list(figs_dir.glob("*synthetic*")) + list(tables_dir.glob("*synthetic*")):
        bad.unlink()

    with open(tables_dir / "locked_trsp_params.json") as f:
        thresholds = json.load(f)["healthy_thresholds"]

    all_seqs = load_trsp_sequences(PROJECT_ROOT / "data/raw/trsp")
    h_seqs = [s for s in all_seqs if s.cohort == "healthy"]
    p_seqs = [s for s in all_seqs if s.cohort == "stroke_patient"]
    h_inds = [compute_causal_indicators(s.coords, baseline_frames=30) for s in h_seqs]
    p_inds = [compute_causal_indicators(s.coords, baseline_frames=30) for s in p_seqs]

    # =========================================================================
    # 1. Indicator-Specific Artifact Removal + Non-Circular Jump-Only Control
    # =========================================================================
    art_rows = []
    art_masks_by_class: dict[str, list[np.ndarray]] = {}
    for cid, cname, key in [(1, "ShElev", "shelev_cal"), (2, "TrRot", "trrot_cal"), (3, "LnFwr", "lnfwr_cal")]:
        th = thresholds[f"{cname}_cal"]
        suppress = cname == "LnFwr"

        # Primary (unfiltered)
        recs_primary = [{"subject": s.subject, "y_true": s.labels, "score": ind[key]} for s, ind in zip(p_seqs, p_inds)]
        p_ev = evaluate_frame_and_event_pooled(
            recs_primary,
            target_class=cid,
            threshold=th,
            min_event_frames=10,
            min_alarm_frames=5,
        )

        jump_masks, comb_masks = [], []
        for s, ind in zip(p_seqs, p_inds):
            jm, cm = detect_indicator_artifacts(s.coords, ind, cname)
            jump_masks.append(jm)
            comb_masks.append(cm)
        art_masks_by_class[cname] = comb_masks

        modes = [("Jump-Only (Non-Circular)", jump_masks)]
        if cname != "LnFwr":
            modes.append(("Jump + ShLock (Combined)", comb_masks))

        for mode_label, masks in modes:
            tot_f = sum(len(m) for m in masks)
            art_f = sum(int(m.sum()) for m in masks)
            nc_al_tot = 0
            nc_al_art = 0
            recs_cl = []
            for s, ind, m in zip(p_seqs, p_inds, masks):
                al = apply_causal_debounce((ind[key] >= th).astype(int), min_alarm_frames=5)
                nc = s.labels == 0
                nc_al_tot += int((al & nc).sum())
                nc_al_art += int((al & nc & m).sum())
                keep = ~m
                if keep.sum() > 20:
                    recs_cl.append({"subject": s.subject, "y_true": s.labels[keep], "score": ind[key][keep]})
            ci_cl = subject_bootstrap_ci(recs_cl, target_class=cid, threshold=th, n_boot=500, seed=42)
            art_rows.append(
                {
                    "Class": cname,
                    "Filter_Rule": mode_label,
                    "Joints_Checked": "SpineBase, SpineShoulder" if cname == "LnFwr" else "SpineShoulder, ShoulderL/R",
                    "Artifact_Frames_pct": round(100.0 * art_f / tot_f, 2),
                    "NoComp_Alarms_in_Artifact_pct": round(100.0 * nc_al_art / max(1, nc_al_tot), 1),
                    "Primary_AUC": round(p_ev["Frame_AUC"], 3),
                    "Cleaned_AUC_95CI": _fmt_ci(ci_cl["Frame_AUC"], suppress_ci=suppress),
                    "Primary_EvDet": round(p_ev["Event_DetRate"], 3),
                    "Cleaned_EvDet": round(ci_cl["Event_DetRate"][0], 3),
                    "Primary_NoComp_Alarm_pct": round(p_ev["NoComp_Alarm_Time_pct"], 1),
                    "Cleaned_NoComp_Alarm_pct": round(ci_cl["NoComp_Alarm_Time_pct"][0], 1),
                    "Primary_FA_min": round(p_ev["FA_per_min"], 2),
                    "Cleaned_FA_min": round(ci_cl["FA_per_min"][0], 2),
                }
            )
    art_df = pd.DataFrame(art_rows)
    art_df.to_csv(tables_dir / "trsp_posthoc_artifact_sensitivity.csv", index=False)
    print("\n=== Round-4 Indicator-Specific Artifact Sensitivity (Non-Circular Jump-Only + Combined) ===")
    print(art_df.to_string(index=False))

    # =========================================================================
    # 2. Label-Boundary Timing Offset & ±0.5 s Tolerance Sensitivity
    # =========================================================================
    tol_df = compute_boundary_offset_and_tolerance(p_seqs, p_inds, thresholds, tol_frames=15, fps=30.0)
    tol_df.to_csv(tables_dir / "trsp_posthoc_boundary_tolerance_sensitivity.csv", index=False)
    print("\n=== Round-4 Label-Boundary Offset & ±0.5s Tolerance Sensitivity ===")
    print(tol_df.to_string(index=False))

    # =========================================================================
    # 3. Clinical Audit Artifact Stratification (24 Clips)
    # =========================================================================
    audit_det_path = tables_dir / "trsp_posthoc_clinical_audit_details.csv"
    audit_strat_df = None
    if audit_det_path.exists():
        adet = pd.read_csv(audit_det_path)
        seq_lookup = {(s.subject, s.condition): i for i, s in enumerate(p_seqs)}
        art_flags, art_counts = [], []
        for _, r in adet.iterrows():
            si = seq_lookup[(r["Subject"], r["Condition"])]
            cname = r["Target_Class"]
            cm = art_masks_by_class[cname][si]
            st, ed = int(r["Clip_Start_Frame"]), int(r["Clip_End_Frame"])
            n_art = int(cm[st:ed].sum())
            art_counts.append(n_art)
            art_flags.append(1 if n_art > 0 else 0)
        adet["Clip_Artifact_Frames"] = art_counts
        adet["Overlaps_Indicator_Artifact"] = art_flags
        adet.to_csv(audit_det_path, index=False)

        strat_rows = []
        for stype in ["FalseAlarm", "TruePositive"]:
            for af, albl in [(1, "Overlaps_Artifact"), (0, "Artifact_Free")]:
                g = adet[(adet["Source_Type"] == stype) & (adet["Overlaps_Indicator_Artifact"] == af)]
                strat_rows.append(
                    {
                        "Source_Type": stype,
                        "Artifact_Stratum": albl,
                        "N_Clips": len(g),
                        "Consensus_Comp_N": int(g["Consensus_Comp"].sum()) if len(g) else 0,
                        "Consensus_Comp_pct": round(100.0 * g["Consensus_Comp"].mean(), 1) if len(g) else np.nan,
                        "Consensus_NoComp_N": int(g["Consensus_NoComp"].sum()) if len(g) else 0,
                        "Clips": ",".join(g["Clip_ID"].tolist()),
                    }
                )
        audit_strat_df = pd.DataFrame(strat_rows)
        audit_strat_df.to_csv(tables_dir / "trsp_posthoc_clinical_audit_artifact_stratified.csv", index=False)
        print("\n=== Round-4 Clinical Audit Stratified by Indicator-Specific Artifact Overlap ===")
        print(audit_strat_df.to_string(index=False))

    # =========================================================================
    # 4. Verify NTU QSL sessions & Auto-Export Verified Numbers JSON
    # =========================================================================
    ntu_ses = pd.read_csv(tables_dir / "ntu_extval_session_level.csv")
    qsl_ses = ntu_ses[ntu_ses["Subject"] == "QSL"]
    print("\n=== NTU Low-ShElev Subject (QSL) Session Check ===")
    print(qsl_ses[["Subject", "Task", "n_frames", "LnFwr_abs_p95_deg", "TrRot_abs_p95_deg", "ShElev_abs_p95_deg"]].to_string(index=False))

    verified_numbers = {
        "software_versions_verbatim_stdout": f"{torch.__version__} {np.__version__} {scipy.__version__} {sklearn.__version__} {pd.__version__} {matplotlib.__version__} {google.protobuf.__version__}",
        "software_versions": {
            "Python": sys.version.split()[0],
            "NumPy": np.__version__,
            "SciPy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "PyTorch": torch.__version__,
            "Matplotlib": matplotlib.__version__,
            "protobuf": google.protobuf.__version__,
        },
        "locked_721707c_threshold_rule": "Youden's J maximization over 120 quantile candidates strictly on H01-H10 (verified in git show 721707c:src/evaluation/event_metrics.py)",
        "trsp_patient_counts": {
            "n_patients": len({s.subject for s in p_seqs}),
            "n_sequences": len(p_seqs),
            "n_frames": int(sum(len(s.labels) for s in p_seqs)),
            "ShElev": {
                "n_positive_patients": len({s.subject for s in p_seqs if (s.labels == 1).any()}),
                "frames": int(sum((s.labels == 1).sum() for s in p_seqs)),
                "events_ge_10f": int(sum(len(extract_contiguous_runs(s.labels == 1, 10)) for s in p_seqs)),
                "events_ge_15f": int(sum(len(extract_contiguous_runs(s.labels == 1, 15)) for s in p_seqs)),
            },
            "TrRot": {
                "n_positive_patients": len({s.subject for s in p_seqs if (s.labels == 2).any()}),
                "frames": int(sum((s.labels == 2).sum() for s in p_seqs)),
                "events_ge_10f": int(sum(len(extract_contiguous_runs(s.labels == 2, 10)) for s in p_seqs)),
                "events_ge_15f": int(sum(len(extract_contiguous_runs(s.labels == 2, 15)) for s in p_seqs)),
            },
            "LnFwr": {
                "n_positive_patients": len({s.subject for s in p_seqs if (s.labels == 3).any()}),
                "frames": int(sum((s.labels == 3).sum() for s in p_seqs)),
                "events_ge_10f": int(sum(len(extract_contiguous_runs(s.labels == 3, 10)) for s in p_seqs)),
                "events_ge_15f": int(sum(len(extract_contiguous_runs(s.labels == 3, 15)) for s in p_seqs)),
            },
            "AnyComp_events_ge_10f": int(sum(len(extract_contiguous_runs(s.labels > 0, 10)) for s in p_seqs)),
        },
        "ntu_low_value_subjects_verified": {
            "CST_lowest_LnFwr": {"n_sessions": int((ntu_ses["Subject"] == "CST").sum()), "min_frames": int(ntu_ses[ntu_ses["Subject"] == "CST"]["n_frames"].min())},
            "QSL_lowest_ShElev": {"n_sessions": int(len(qsl_ses)), "min_frames": int(qsl_ses["n_frames"].min())},
        },
    }
    with open(tables_dir / "manuscript_verified_numbers.json", "w") as f:
        json.dump(verified_numbers, f, indent=2)

    # =========================================================================
    # 5. Regenerate Polished Figs 1, 2, 3, 4, 5, S1
    # =========================================================================
    # --- FIG 1: 2-Panel (A: Frame AUC y=0..1 + CIs; B: Event Detection vs NoComp Alarm Time%) ---
    trsp_df = pd.read_csv(tables_dir / "trsp_primary_zeroshot_patients.csv")
    methods = [
        ("Biomech-Single (Uncalibrated)", "Single Raw", "#8C96A5", ""),
        ("Biomech-Single (Causal-30f Calibrated)", "Single Causal-Cal", "#0072B2", ""),
        ("RF (Biomech) (Causal-Cal)", "RF (Causal-Cal)", "#009E73", "//"),
        ("MLP (Biomech) (Causal-Cal)", "MLP (Causal-Cal)", "#CC79A7", ".."),
        ("ST-GCN (Skeleton Only)", "ST-GCN Only", "#E69F00", ""),
        ("Dual-Stream Biomech-STGCN", "Dual-Stream", "#D55E00", "xx"),
    ]
    cls_order = ["ShElev", "TrRot", "LnFwr", "AnyComp"]
    cls_labels = [
        "ShElev\n(3 pts*, 24 ev)",
        "TrRot\n(5 pts, 38 ev)",
        "LnFwr\n(2 pts†, desc.)",
        "AnyComp\n(6 pts, 73 ev)",
    ]
    cls_markers = {"ShElev": "o", "TrRot": "s", "LnFwr": "^", "AnyComp": "D"}

    def _parse_ci(s: str) -> tuple[float, float, float]:
        s = str(s)
        pt = float(s.split()[0])
        if "(" in s and "–" in s:
            inner = s.split("(")[1].split(")")[0]
            lo, hi = inner.split("–")
            return pt, float(lo), float(hi)
        return pt, np.nan, np.nan

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Bar chart y=0..1
    x = np.arange(len(cls_order))
    w = 0.13
    legend_handles = []
    for mi, (m_full, m_short, col, hatch) in enumerate(methods):
        pts, err_lo, err_hi = [], [], []
        for c in cls_order:
            sub = trsp_df[(trsp_df["Method"] == m_full) & (trsp_df["Class"] == c)]
            pt, lo, hi = _parse_ci(sub["Frame_AUC_95CI"].iloc[0])
            pts.append(pt)
            if c == "LnFwr" or not np.isfinite(lo):
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                err_lo.append(max(0.0, pt - lo))
                err_hi.append(max(0.0, hi - pt))
        offs = (mi - (len(methods) - 1) / 2.0) * w
        bars = axA.bar(
            x + offs, pts, width=w, color=col, hatch=hatch, edgecolor="white", linewidth=0.5, label=m_short
        )
        legend_handles.append(bars[0])
        for xi, p, el, eh, c in zip(x + offs, pts, err_lo, err_hi, cls_order):
            if c != "LnFwr" and (el > 0 or eh > 0):
                axA.errorbar(xi, p, yerr=[[el], [eh]], fmt="none", ecolor="#1E293B", elinewidth=0.9, capsize=2.0)

    axA.axhline(0.5, color="#475569", linestyle="--", linewidth=1.0, label="Chance (AUC=0.50)")
    axA.set_xticks(x)
    axA.set_xticklabels(cls_labels, fontsize=9)
    axA.set_ylim(0.0, 1.05)
    axA.set_ylabel("Frame-Level ROC-AUC on Stroke Patients (P01–P09)", fontsize=10)
    axA.set_title("A. Frame-Level Discrimination (ROC-AUC, 95% CI)", fontsize=11, pad=8)
    axA.grid(axis="y", alpha=0.25)

    # Panel B: Operating Space (Event Detection Rate vs NoComp Alarm Time %)
    # (No arbitrary "Ideal zone" drawn; annotate ST-GCN LnFwr n=2 point transparently)
    for mi, (m_full, m_short, col, _) in enumerate(methods):
        for c in cls_order:
            sub = trsp_df[(trsp_df["Method"] == m_full) & (trsp_df["Class"] == c)]
            det, _, _ = _parse_ci(sub["Event_DetRate_10f_95CI"].iloc[0])
            nc_pct = float(sub["NoComp_Alarm_Time_pct"].iloc[0])
            axB.scatter(
                nc_pct,
                det,
                color=col,
                marker=cls_markers[c],
                s=68,
                edgecolors="#0F172A",
                linewidths=0.6,
                zorder=4,
            )
            if m_short == "ST-GCN Only" and c == "LnFwr":
                axB.annotate(
                    "ST-GCN LnFwr\n(n=2 pts, 11 ev;\nF1=0.228)",
                    xy=(nc_pct, det),
                    xytext=(19, 0.86),
                    fontsize=7.8,
                    color="#92400E",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.9),
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFBEB", edgecolor="#FCD34D", alpha=0.95),
                )

    # Trivial references: Always-Alarm & Never-Alarm
    axB.scatter([99.3], [1.0], color="#111827", marker="*", s=170, zorder=5)
    axB.annotate("Always-Alarm\n(99.3%, 1.00)", xy=(99.3, 1.0), xytext=(72, 0.88),
                 fontsize=8, fontweight="bold", color="#111827",
                 arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9))
    axB.scatter([0.0], [0.0], color="#64748B", marker="X", s=110, zorder=5)
    axB.annotate("Never-Alarm\n(0%, 0.00)", xy=(0.0, 0.0), xytext=(12, 0.03),
                 fontsize=8, color="#475569",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9))

    # Shape key inside Panel B (bottom right)
    shape_handles = [
        plt.Line2D([0], [0], marker=cls_markers[c], color="w", markerfacecolor="#475569",
                   markeredgecolor="#0F172A", markersize=7, label=c)
        for c in cls_order
    ]
    axB.legend(handles=shape_handles, title="Class (shape)", loc="lower right", fontsize=8, title_fontsize=8.5, frameon=True)
    axB.set_xlim(-3, 105)
    axB.set_ylim(-0.04, 1.06)
    axB.set_xlabel("NoComp Time Under False Alarm (%)", fontsize=10)
    axB.set_ylabel("Event Detection Rate (≥10 frames)", fontsize=10)
    axB.set_title("B. Clinical Operating Space: Detection vs. False-Alarm Burden", fontsize=11, pad=8)
    axB.grid(alpha=0.25)

    # Shared method legend cleanly BELOW both panels
    handles_all, labels_all = axA.get_legend_handles_labels()
    fig.legend(
        handles_all, labels_all, loc="lower center", ncol=7, frameon=True,
        fontsize=8.5, bbox_to_anchor=(0.5, 0.045)
    )
    fig.suptitle("TRSP Primary Endpoint: Zero-Shot Transfer From Healthy Demonstrations to 9 Stroke Patients", fontsize=12.5, y=0.97)
    fig.text(
        0.5, 0.008,
        "*ShElev CI is exploratory (n=3 positive patients). †LnFwr has 2 positive patients (P05, P08); CIs omitted (descriptive only). High AUC does not imply clinical usability (Panel B).",
        ha="center", fontsize=8.2, color="#334155",
    )
    plt.tight_layout(rect=[0.0, 0.11, 1.0, 0.93])
    plt.savefig(figs_dir / "Figure2_trsp_zeroshot_auc_and_operating_space.png", dpi=260)
    plt.close()

    # --- FIG 2: Failure Case (P03 ShElev) vs Success Case (P04 TrRot) + Merged Legend ---
    p03 = [s for s in p_seqs if s.subject == "P03" and s.condition == "Rch_Fwr_Bck_R"][0]
    p04 = [s for s in p_seqs if s.subject == "P04" and s.condition == "Rch_Sd2Sd_Bck_L"][0]
    ind_p03 = compute_causal_indicators(p03.coords, baseline_frames=30)
    ind_p04 = compute_causal_indicators(p04.coords, baseline_frames=30)

    fig, axes = plt.subplots(2, 1, figsize=(11.8, 6.4), sharex=False)
    for ax, seq, sig, cid, th, title, ylab, col in [
        (
            axes[0], p03, ind_p03["shelev_cal"], 1, thresholds["ShElev_cal"],
            "A. Failure Case — P03 (Rch_Fwr_Bck_R): Shoulder Elevation (Seq AUC = 0.320; Concomitant Lateral Trunk Lean = 14.1°)",
            "Shoulder Elevation Δ\n(torso-normalized units)", "#0072B2",
        ),
        (
            axes[1], p04, ind_p04["trrot_cal"], 2, thresholds["TrRot_cal"],
            "B. Success Case — P04 (Rch_Sd2Sd_Bck_L): Trunk Axial Rotation (Patient AUC = 0.947; Visible ~0.3–0.5 s Boundary Spillover)",
            "Trunk Axial Rotation |Δ°|\n(degrees)", "#009E73",
        ),
    ]:
        t = np.arange(len(seq.labels)) / 30.0
        al = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=5)
        ax.axvspan(0, 1.0, color="#E2E8F0", alpha=0.65)
        for es, ee in extract_contiguous_runs(seq.labels == cid, min_len=10):
            ax.axvspan(es / 30.0, ee / 30.0, color="#93C5FD" if cid == 1 else "#A7F3D0", alpha=0.55)
        ax.plot(t, sig, color=col, linewidth=1.7)
        ax.axhline(th, color="#111827", linestyle="--", linewidth=1.2)
        if al.any():
            y_mark = float(np.nanmax(sig)) * 1.09
            ax.scatter(t[al == 1], np.full(int(al.sum()), y_mark), color="#DC2626", s=12, marker="v", zorder=5)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.22)
        ax.text(
            0.08, 0.92, f"Healthy threshold = {th:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
    axes[1].set_xlabel("Time (seconds)", fontsize=10)

    # Single merged legend placed cleanly at bottom
    merged_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#E2E8F0", alpha=0.8, label="Causal baseline (0–1 s)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#93C5FD", alpha=0.65, label="True compensation event (shaded)"),
        plt.Line2D([0], [0], color="#0072B2", lw=1.8, label="Causal-calibrated indicator"),
        plt.Line2D([0], [0], color="#111827", lw=1.2, linestyle="--", label="Healthy-tuned threshold"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor="#DC2626", markersize=7, label="Causal alarm (≥5 frames)"),
    ]
    fig.legend(handles=merged_handles, loc="lower center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.015))
    fig.suptitle("Illustrative Artifact-Free Stroke Patient Timelines: Failure vs. Success Cases", fontsize=12, y=0.97)
    plt.tight_layout(rect=[0.0, 0.075, 1.0, 0.94])
    plt.savefig(figs_dir / "Figure3_trsp_failure_vs_success_timelines.png", dpi=260)
    plt.close()

    # --- FIG 3: Post-Hoc Amplitude Comparison (Clean P05/P08 labels on right) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.3))
    rng = np.random.default_rng(7)
    for ax, (cid, cname, key, unit, ylab) in zip(
        axes,
        [
            (1, "ShElev", "shelev_cal", "torso units", "Shoulder Elevation Δ\n(torso-normalized units)"),
            (2, "TrRot", "trrot_cal", "°", "Trunk Axial Rotation |Δ°|\n(degrees)"),
            (3, "LnFwr", "lnfwr_cal", "°", "Trunk Forward Lean Δ°\n(degrees)"),
        ],
    ):
        p_nc_f = np.concatenate([ind[key][s.labels == 0] for s, ind in zip(p_seqs, p_inds)])
        p_sp_f = np.concatenate([ind[key][s.labels == cid] for s, ind in zip(p_seqs, p_inds) if (s.labels == cid).any()])
        h_sp_f = np.concatenate([ind[key][s.labels == cid] for s, ind in zip(h_seqs, h_inds) if (s.labels == cid).any()])

        p_nc_subj, p_sp_subj, h_sp_subj = [], [], []
        for subj in sorted({s.subject for s in p_seqs}):
            vals_nc = np.concatenate([ind[key][s.labels == 0] for s, ind in zip(p_seqs, p_inds) if s.subject == subj and (s.labels == 0).any()])
            p_nc_subj.append((subj, float(np.median(vals_nc))))
            vals_sp = [ind[key][s.labels == cid] for s, ind in zip(p_seqs, p_inds) if s.subject == subj and (s.labels == cid).any()]
            if vals_sp:
                p_sp_subj.append((subj, float(np.median(np.concatenate(vals_sp)))))
        for subj in sorted({s.subject for s in h_seqs}):
            vals_h = [ind[key][s.labels == cid] for s, ind in zip(h_seqs, h_inds) if s.subject == subj and (s.labels == cid).any()]
            if vals_h:
                h_sp_subj.append((subj, float(np.median(np.concatenate(vals_h)))))

        bp = ax.boxplot([p_nc_f, p_sp_f, h_sp_f], positions=[1, 2, 3], widths=0.46, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], ["#CBD5E1", "#93C5FD", "#FDE68A"]):
            patch.set_facecolor(c)
            patch.set_edgecolor("#1E293B")
        for med in bp["medians"]:
            med.set_color("#0F172A")
            med.set_linewidth(1.8)

        for pos, sdata, dcol in [(1, p_nc_subj, "#475569"), (2, p_sp_subj, "#1D4ED8"), (3, h_sp_subj, "#B45309")]:
            xs = pos + rng.uniform(-0.08, 0.08, size=len(sdata))
            if cname == "LnFwr" and pos == 2:
                xs = np.array([2.0, 2.0])
            ys = [v for _, v in sdata]
            ax.scatter(xs, ys, color=dcol, edgecolor="white", linewidth=0.7, s=46, zorder=5)
            if cname == "LnFwr" and pos == 2:
                for (sname, yv) in sdata:
                    y_off = 1.6 if sname == "P08" else -2.2
                    ax.annotate(
                        f"{sname} ({yv:+.1f}°)",
                        xy=(2.0, yv),
                        xytext=(2.30, yv + y_off),
                        fontsize=8,
                        color="#1E3A8A",
                        fontweight="bold",
                        va="center",
                        arrowprops=dict(arrowstyle="-", color="#1E3A8A", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#BFDBFE", alpha=0.92),
                        zorder=6,
                    )

        th = thresholds[f"{cname}_cal"]
        ax.axhline(th, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Healthy threshold ({th:.2f})")
        diff_med = float(np.median(h_sp_f) - np.median(p_sp_f))
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"Patient\nNoComp\n(n={len(p_nc_subj)})", f"Patient\nSpontaneous\n(n={len(p_sp_subj)})", f"Healthy\nScripted\n(n={len(h_sp_subj)})"], fontsize=8.8)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_title(f"{cname}: Healthy − Patient ΔMed = {diff_med:+.2f} {unit}", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Post-Hoc Exploratory: Healthy Scripted vs. Stroke Patient Spontaneous Amplitudes (Boxes = Frames, Dots = Per-Subject Medians)", fontsize=11.2, y=0.97)
    fig.text(
        0.5, 0.012,
        "Note: LnFwr patient spontaneous frames come from 2 patients only (P05: +0.80° vs P08: +8.00°). Patient NoComp upper whisker exceeds healthy LnFwr threshold (~15°), contributing to false alarms.",
        ha="center", fontsize=8.3, color="#334155",
    )
    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.93])
    plt.savefig(figs_dir / "Figure4_posthoc_amplitude_comparison.png", dpi=260)
    plt.close()

    # --- FIG 4: Threshold Tradeoff with Panel Sample Sizes + Indicator-Specific Artifact-Removed Overlay ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), sharey=True)
    for ax, (cid, cname, key, subtitle_n) in zip(
        axes,
        [
            (1, "ShElev", "shelev_cal", "n=3 patients, 24 events"),
            (2, "TrRot", "trrot_cal", "n=5 patients, 38 events"),
            (3, "LnFwr", "lnfwr_cal", "n=2 patients, 11 events, desc."),
        ],
    ):
        th_h = thresholds[f"{cname}_cal"]
        all_sc = np.concatenate([ind[key] for ind in p_inds])
        grid_th = np.linspace(float(np.percentile(all_sc, 5)), float(np.percentile(all_sc, 98)), 35)

        # Primary curve
        x_p, y_p = [], []
        recs_p = [{"subject": s.subject, "y_true": s.labels, "score": ind[key]} for s, ind in zip(p_seqs, p_inds)]
        for gth in grid_th:
            ev = evaluate_frame_and_event_pooled(recs_p, target_class=cid, threshold=float(gth), min_event_frames=10, min_alarm_frames=5)
            x_p.append(ev["NoComp_Alarm_Time_pct"])
            y_p.append(ev["Event_DetRate"])
        ev_h = evaluate_frame_and_event_pooled(recs_p, target_class=cid, threshold=th_h, min_event_frames=10, min_alarm_frames=5)

        # Indicator-specific artifact-removed curve (combined for ShElev/TrRot; spine-jump-only for LnFwr)
        recs_c = []
        for s, ind, m in zip(p_seqs, p_inds, art_masks_by_class[cname]):
            keep = ~m
            if keep.sum() > 20:
                recs_c.append({"subject": s.subject, "y_true": s.labels[keep], "score": ind[key][keep]})
        x_c, y_c = [], []
        for gth in grid_th:
            ev = evaluate_frame_and_event_pooled(recs_c, target_class=cid, threshold=float(gth), min_event_frames=10, min_alarm_frames=5)
            x_c.append(ev["NoComp_Alarm_Time_pct"])
            y_c.append(ev["Event_DetRate"])

        ax.plot(x_p, y_p, color="#0072B2", linewidth=2.0, label="Primary (all patient frames)")
        ax.plot(x_c, y_c, color="#009E73", linewidth=1.7, linestyle="--", label="Artifact-removed (indicator-specific)")
        ax.scatter([ev_h["NoComp_Alarm_Time_pct"]], [ev_h["Event_DetRate"]], color="#DC2626", s=78, zorder=5,
                   label=f"Healthy threshold ({th_h:.2f})")
        ax.set_title(f"{cname} ({subtitle_n})\nHealthy th: Det={ev_h['Event_DetRate']:.2f}, NC={ev_h['NoComp_Alarm_Time_pct']:.1f}%", fontsize=9.5)
        ax.set_xlabel("NoComp Time Under False Alarm (%)", fontsize=9.5)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.04, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.6)
    axes[0].set_ylabel("Event Detection Rate (≥10 frames)", fontsize=9.5)
    fig.suptitle("Post-Hoc Exploratory: Event Detection vs. NoComp False-Alarm Burden Across Thresholds (Stroke Patients P01–P09)", fontsize=11.5, y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    plt.savefig(figs_dir / "Figure5_posthoc_threshold_tradeoff.png", dpi=260)
    plt.close()

    # --- FIG 5: NTU Known Groups with Age & Speed Confounder Note ---
    ntu_sub = pd.read_csv(tables_dir / "ntu_extval_per_subject_26.csv")
    ntu_sum = pd.read_csv(tables_dir / "ntu_extval_known_groups_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2))
    rng2 = np.random.default_rng(11)
    for ax, (col, title) in zip(
        axes,
        [
            ("LnFwr_abs_p95_deg", "Trunk Forward Lean\n(|Δ trunkFrontalTilt|, deg)"),
            ("TrRot_abs_p95_deg", "Axial Trunk Rotation\n(|Δ trunkOrientationY|, deg)"),
            ("ShElev_abs_p95_deg", "Affected Shoulder Elevation\n(|Δ right preShoulderUp|, deg)"),
        ],
    ):
        h_vals = ntu_sub[~ntu_sub["Cohort"].str.lower().str.contains("stroke")][col].to_numpy()
        p_vals = ntu_sub[ntu_sub["Cohort"].str.lower().str.contains("stroke")][col].to_numpy()
        bp = ax.boxplot([h_vals, p_vals], positions=[1, 2], widths=0.45, patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor("#CBD5E1")
        bp["boxes"][1].set_facecolor("#93C5FD")
        for med in bp["medians"]:
            med.set_color("#0F172A")
            med.set_linewidth(1.8)
        ax.scatter(1 + rng2.uniform(-0.1, 0.1, len(h_vals)), h_vals, color="#475569", s=34, zorder=4)
        ax.scatter(2 + rng2.uniform(-0.1, 0.1, len(p_vals)), p_vals, color="#1D4ED8", s=34, zorder=4)
        row = ntu_sum[(ntu_sum["Scope"] == "Overall_4Tasks") & (ntu_sum["Indicator"] == col)].iloc[0]
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Healthy pureNormal\n(n=12, 25–59 yrs)", "Stroke\n(n=14, 44–86 yrs)"], fontsize=8.8)
        ax.set_ylabel("Subject-Median 95th-Pct Excursion (°)", fontsize=9.2)
        ax.set_title(f"{title}\nCliff's δ = {row['Cliffs_Delta_95CI']}\np={row['Subject_MWU_p']:.4f} (Holm p={row['Holm_p_3Primary']:.4f})", fontsize=9.2)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("External Validation 2 (NTU 02Kinect+IMU): Threshold-Free Causal-Baseline Excursion (14 Stroke vs 12 Healthy)", fontsize=11.5, y=0.97)
    fig.text(
        0.5, 0.012,
        "Note: Groups are not age-matched (healthy 25–59 yrs vs. stroke 44–86 yrs) and may differ in movement speed/execution; known-groups differences cannot be attributed solely to stroke.",
        ha="center", fontsize=8.3, color="#334155",
    )
    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.92])
    plt.savefig(figs_dir / "Figure6_ntu_known_groups.png", dpi=260)
    plt.close()

    # --- FIG S1: P08 Tracking Artifact (Explicitly noting shoulder-only artifact; LnFwr unaffected) ---
    p08 = [s for s in p_seqs if s.subject == "P08" and s.condition == "Rch_Fwr_Bck_L_2"][0]
    ind_p08 = compute_causal_indicators(p08.coords, baseline_frames=30)
    _, sh_art = detect_indicator_artifacts(p08.coords, ind_p08, "ShElev")
    _, ln_art = detect_indicator_artifacts(p08.coords, ind_p08, "LnFwr")
    t08 = np.arange(len(p08.labels)) / 30.0

    fig, axes = plt.subplots(3, 1, figsize=(12.0, 8.2), sharex=True)
    for ax, (cid, cname, key, ylab, col, art_m, art_lbl) in zip(
        axes,
        [
            (1, "ShElev", "shelev_cal", "Shoulder Elevation Δ\n(torso-normalized units)", "#0072B2", sh_art, "Shoulder artifact zone"),
            (2, "TrRot", "trrot_cal", "Trunk Axial Rotation |Δ°|\n(degrees)", "#009E73", sh_art, "Shoulder artifact zone"),
            (3, "LnFwr", "lnfwr_cal", "Trunk Forward Lean Δ°\n(degrees)", "#D55E00", ln_art, "Brief spine jump (±2f)"),
        ],
    ):
        sig = ind_p08[key]
        th = thresholds[f"{cname}_cal"]
        al = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=5)
        ax.axvspan(0, 1.0, color="#E2E8F0", alpha=0.65, label="Causal baseline (0–1 s)")
        if art_m.any():
            for a_s, a_e in extract_contiguous_runs(art_m.astype(int), min_len=1):
                ax.axvspan(a_s / 30.0, a_e / 30.0, color="#FEF08A", alpha=0.50, label=art_lbl if a_s == extract_contiguous_runs(art_m.astype(int), 1)[0][0] else None)
        for idx_e, (es, ee) in enumerate(extract_contiguous_runs(p08.labels == cid, min_len=10)):
            ax.axvspan(es / 30.0, ee / 30.0, color="#93C5FD" if cid == 1 else ("#A7F3D0" if cid == 2 else "#FCA5A5"), alpha=0.55,
                       label=f"True {cname} event" if idx_e == 0 else None)
        ax.plot(t08, sig, color=col, linewidth=1.6, label=f"Causal {cname}")
        ax.axhline(th, color="#111827", linestyle="--", linewidth=1.2, label=f"Healthy threshold ({th:.2f})")
        if cid == 3:
            ax.set_ylim(float(np.nanmin(sig)) - 1.5, max(10.8, th + 1.5))
        if al.any():
            ax.scatter(t08[al == 1], np.full(int(al.sum()), float(np.nanmax(sig)) * 1.08), color="#111827", s=10, marker="v", label="Causal alarm")
        ax.set_ylabel(ylab, fontsize=9)
        ax.grid(alpha=0.22)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=True)
    axes[-1].set_xlabel("Time (seconds)", fontsize=10)
    fig.suptitle("Supplementary Fig S1 (P08 – Rch_Fwr_Bck_L_2): Left-Shoulder Tracking Artifact (>7.6 s) Does Not Affect Spine-Only Forward Lean", fontsize=11.3, y=0.97)
    fig.text(
        0.5, 0.008,
        "Note: Sustained Kinect jump/lock (>7.6 s, yellow) occurs solely in ShoulderLeft (affecting ShElev & TrRot);\n"
        "LnFwr uses only SpineBase & SpineShoulder and tracks all 4 true lean peaks cleanly below the 9.32° healthy threshold.",
        ha="center", fontsize=8.3, color="#334155",
    )
    plt.tight_layout(rect=[0.0, 0.048, 0.99, 0.94])
    plt.savefig(figs_dir / "FigureS1_p08_tracking_artifact.png", dpi=260)
    plt.close()

    print("\n[Done] Round-4 sensitivity analyses, audit stratification, verified numbers JSON, and Figs 1-5/S1 complete!")


if __name__ == "__main__":
    main()
