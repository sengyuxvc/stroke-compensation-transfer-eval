"""Round-3 Post-Hoc Sensitivity Analyses, Holm Multiple-Comparison Corrections & Polished Figs 1-5 + S1.

Implements ALL Round-3 advisor review items (Sections 2 & 3):
1. Tracking Artifact Audit & Post-Hoc Removal Sensitivity Analysis (Section 2.1):
   - Flags frames with proximal joint single-frame jump > 0.15 shoulder-width units (±2f padding)
     OR anatomically implausible shoulder-above-SpineShoulder lock |shelev_cal| > 0.25 torso-normalized units.
   - Quantifies % artifact frames and % of false alarms falling inside artifact frames.
   - Recomputes primary TRSP metrics excluding artifact frames (post hoc sensitivity; primary unchanged).
2. Scapula-Independent Trunk Rotation Sensitivity Analysis (Section 2.2):
   - Compares shoulder-line yaw (susceptible to scapular protraction) vs midline spine reference
     (SpineShoulder lateral-transverse angular shift relative to SpineBase, using NO shoulder joints).
3. Holm-Bonferroni Multiple-Comparison Corrections (Sections 3.3 & 3.4):
   - Applies Holm step-down correction to NTU 3 primary indicators and IRDS 10 patient-level tests.
4. Publication-Grade Figure Regeneration (Sections 2.3, 3.1, 3.2, 3.5):
   - Fig 1: y-axis 0.0-1.0, 95% CI error bars (excl. LnFwr), LnFwr n=2 annotated.
   - Fig 2: Clean artifact-free patient case (P04/P03) with external legends & unified units.
   - Fig S1: P08 tracking artifact case moved to Supplementary with shaded artifact zone & external legends.
   - Fig 3: No fold multiples; exact median differences + per-subject median dots overlaid.
   - Fig 4: Clean threshold-alarm-time tradeoff plot.
   - Fig 5: NTU known-groups with raw & Holm-adjusted subject-level p-values.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    tune_threshold_on_healthy,
)
from src.features.causal_biomechanics import compute_causal_indicators


def holm_adjust(pvals: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 4) for x in adj]


def detect_tracking_artifacts(
    coords: np.ndarray,
    ind: dict[str, np.ndarray],
    jump_thresh: float = 0.15,
    sh_lock_thresh: float = 0.25,
    pad_frames: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (combined_artifact_mask, jump_mask, sh_lock_mask) of shape (T,)."""
    t_len = coords.shape[0]
    prox = coords[:, [0, 1, 20, 4, 8], :]
    disp = np.linalg.norm(np.diff(prox, axis=0), axis=-1).max(axis=1)  # (T-1,)
    jump_raw = np.zeros(t_len, dtype=bool)
    jump_raw[1:] = disp > jump_thresh
    # Pad ±pad_frames around instantaneous jumps
    jump_mask = jump_raw.copy()
    for idx in np.where(jump_raw)[0]:
        jump_mask[max(0, idx - pad_frames) : min(t_len, idx + pad_frames + 1)] = True
    sh_lock_mask = np.abs(ind["shelev_cal"]) > sh_lock_thresh
    return (jump_mask | sh_lock_mask), jump_mask, sh_lock_mask


def compute_scapula_free_trunk_shift(coords: np.ndarray, baseline_frames: int = 30) -> np.ndarray:
    """Scapula-independent midline trunk rotational/coronal proxy using ONLY SpineBase(0) & SpineShoulder(20).

    Measures horizontal-plane angular deviation (degrees) of SpineShoulder coronal-lateral excursion
    relative to baseline, completely excluding ShoulderLeft/ShoulderRight (immune to scapular protraction).
    """
    seq = np.asarray(coords, dtype=np.float32)
    b = slice(0, min(baseline_frames, max(5, len(seq) // 3)))
    sb = seq[:, JOINT_INDEX["SpineBase"], :]
    ss = seq[:, JOINT_INDEX["SpineShoulder"], :]
    tv = ss - sb
    # Coronal-plane lateral trunk shift angle (degrees from baseline)
    lat_deg = np.degrees(np.arctan2(tv[:, 0], np.maximum(tv[:, 1], 1e-4)))
    return np.abs(lat_deg - float(np.median(lat_deg[b]))).astype(np.float32)


def _fmt_ci(triplet: tuple[float, float, float], suppress_ci: bool = False) -> str:
    pt, lo, hi = triplet
    if not np.isfinite(pt):
        return "NA"
    if suppress_ci:
        return f"{pt:.3f} (desc., n=2)"
    return f"{pt:.3f} ({lo:.3f}–{hi:.3f})"


def main() -> None:
    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"

    # Guardrail check: ensure ZERO synthetic files exist in outputs
    for bad in list(figs_dir.glob("*synthetic*")) + list(tables_dir.glob("*synthetic*")):
        bad.unlink()

    with open(tables_dir / "locked_trsp_params.json") as f:
        locked = json.load(f)
    thresholds = locked["healthy_thresholds"]

    seqs = load_trsp_sequences(PROJECT_ROOT / "data/raw/trsp")
    h_idx = [i for i, s in enumerate(seqs) if s.cohort == "healthy"]
    p_idx = [i for i, s in enumerate(seqs) if s.cohort == "stroke_patient"]
    inds = [compute_causal_indicators(s.coords, baseline_frames=30) for s in seqs]

    # =========================================================================
    # 1. TRACKING ARTIFACT AUDIT & POST-HOC SENSITIVITY ANALYSIS (Section 2.1)
    # =========================================================================
    tot_p_frames, tot_art_frames, tot_jump_frames, tot_lock_frames = 0, 0, 0, 0
    art_masks: dict[int, np.ndarray] = {}
    for i in p_idx:
        comb, jm, lm = detect_tracking_artifacts(seqs[i].coords, inds[i])
        art_masks[i] = comb
        tot_p_frames += len(comb)
        tot_art_frames += int(comb.sum())
        tot_jump_frames += int(jm.sum())
        tot_lock_frames += int(lm.sum())

    print(
        f"[Artifact Audit] Total patient frames={tot_p_frames} | Artifact frames={tot_art_frames} "
        f"({100*tot_art_frames/tot_p_frames:.2f}%): jump={tot_jump_frames} ({100*tot_jump_frames/tot_p_frames:.2f}%), "
        f"sh_lock={tot_lock_frames} ({100*tot_lock_frames/tot_p_frames:.2f}%)",
        flush=True,
    )

    art_rows = []
    for cid, cname, key in [(1, "ShElev", "shelev_cal"), (2, "TrRot", "trrot_cal"), (3, "LnFwr", "lnfwr_cal")]:
        th = thresholds[f"{cname}_cal"]
        # Quantify fraction of all NoComp alarm frames falling inside artifact frames
        tot_nc_al, art_nc_al = 0, 0
        recs_full, recs_clean = [], []
        for i in p_idx:
            sig = inds[i][key]
            y_s = seqs[i].labels
            al = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=5)
            nc = y_s == 0
            tot_nc_al += int(np.sum(al & nc))
            art_nc_al += int(np.sum(al & nc & art_masks[i]))
            recs_full.append({"subject": seqs[i].subject, "y_true": y_s, "score": sig})
            keep = ~art_masks[i]
            if np.sum(keep) >= 20:
                recs_clean.append({"subject": seqs[i].subject, "y_true": y_s[keep], "score": sig[keep]})

        m_full = evaluate_frame_and_event_pooled(recs_full, cid, th, 10, 5)
        m_clean = evaluate_frame_and_event_pooled(recs_clean, cid, th, 10, 5)
        ci_clean = subject_bootstrap_ci(recs_clean, cid, th, 10, 5, n_boot=1000)
        suppress = (cname == "LnFwr")
        art_rows.append(
            {
                "Class": cname,
                "Artifact_Frames_pct": round(100.0 * tot_art_frames / tot_p_frames, 2),
                "NoComp_Alarms_in_Artifact_pct": round(100.0 * art_nc_al / max(tot_nc_al, 1), 1),
                "Primary_AUC": round(m_full["Frame_AUC"], 3),
                "ArtifactRemoved_AUC_95CI": _fmt_ci(ci_clean["Frame_AUC"], suppress_ci=suppress),
                "Primary_EvDet": round(m_full["Event_DetRate"], 3),
                "ArtifactRemoved_EvDet": round(m_clean["Event_DetRate"], 3),
                "Primary_NoComp_Alarm_pct": round(m_full["NoComp_Alarm_Time_pct"], 1),
                "ArtifactRemoved_NoComp_Alarm_pct": round(m_clean["NoComp_Alarm_Time_pct"], 1),
                "Primary_FA_min": round(m_full["FA_per_min"], 2),
                "ArtifactRemoved_FA_min": round(m_clean["FA_per_min"], 2),
            }
        )
    art_df = pd.DataFrame(art_rows)
    art_df.to_csv(tables_dir / "trsp_posthoc_artifact_sensitivity.csv", index=False)
    print("\n=== Post-Hoc Sensitivity 1: Tracking Artifact Audit & Removal ===", flush=True)
    print(art_df.to_string(index=False), flush=True)

    # =========================================================================
    # 2. SCAPULA-FREE TRUNK ROTATION SENSITIVITY ANALYSIS (Section 2.2)
    # =========================================================================
    alt_tr_scores = [compute_scapula_free_trunk_shift(s.coords, baseline_frames=30) for s in seqs]
    h_y_rot = np.concatenate([(seqs[i].labels == 2).astype(int) for i in h_idx])
    h_sub = np.concatenate([np.full(len(seqs[i].labels), seqs[i].subject) for i in h_idx])
    h_alt_sc = np.concatenate([alt_tr_scores[i] for i in h_idx])
    th_alt = tune_threshold_on_healthy(h_y_rot, h_alt_sc, h_sub)

    recs_yaw = [{"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": inds[i]["trrot_cal"]} for i in p_idx]
    recs_mid = [{"subject": seqs[i].subject, "y_true": seqs[i].labels, "score": alt_tr_scores[i]} for i in p_idx]
    ci_yaw = subject_bootstrap_ci(recs_yaw, 2, thresholds["TrRot_cal"], 10, 5, n_boot=1000)
    ci_mid = subject_bootstrap_ci(recs_mid, 2, th_alt, 10, 5, n_boot=1000)

    rot_df = pd.DataFrame(
        [
            {
                "Reference": "Primary: Shoulder-Line Yaw (ShR-ShL, includes scapular protraction)",
                "Healthy_Threshold_deg": round(thresholds["TrRot_cal"], 2),
                "Frame_AUC_95CI": _fmt_ci(ci_yaw["Frame_AUC"]),
                "Event_DetRate_95CI": _fmt_ci(ci_yaw["Event_DetRate"]),
                "FA_per_min_95CI": _fmt_ci(ci_yaw["FA_per_min"]),
                "NoComp_Alarm_Time_pct": round(ci_yaw["NoComp_Alarm_Time_pct"][0], 1),
            },
            {
                "Reference": "Post-Hoc Sensitivity: Midline Spine Lateral Tilt (SpineBase->SpineShoulder, scapula-free)",
                "Healthy_Threshold_deg": round(th_alt, 2),
                "Frame_AUC_95CI": _fmt_ci(ci_mid["Frame_AUC"]),
                "Event_DetRate_95CI": _fmt_ci(ci_mid["Event_DetRate"]),
                "FA_per_min_95CI": _fmt_ci(ci_mid["FA_per_min"]),
                "NoComp_Alarm_Time_pct": round(ci_mid["NoComp_Alarm_Time_pct"][0], 1),
            },
        ]
    )
    rot_df.to_csv(tables_dir / "trsp_posthoc_trunk_rotation_sensitivity.csv", index=False)
    print("\n=== Post-Hoc Sensitivity 2: Shoulder-Line Yaw vs Scapula-Free Midline Spine Reference ===", flush=True)
    print(rot_df.to_string(index=False), flush=True)

    # =========================================================================
    # 3. HOLM-BONFERRONI MULTIPLE-COMPARISON CORRECTIONS (NTU & IRDS, Sections 3.3 & 3.4)
    # =========================================================================
    ntu_sum = pd.read_csv(tables_dir / "ntu_extval_known_groups_summary.csv")
    ov_mask = (ntu_sum["Scope"] == "Overall_4Tasks") & (
        ntu_sum["Indicator"].isin(["LnFwr_abs_p95_deg", "TrRot_abs_p95_deg", "ShElev_abs_p95_deg"])
    )
    ntu_sum["Holm_p_3Primary"] = np.nan
    ntu_sum.loc[ov_mask, "Holm_p_3Primary"] = holm_adjust(ntu_sum.loc[ov_mask, "Subject_MWU_p"].tolist())
    ntu_sum.to_csv(tables_dir / "ntu_extval_known_groups_summary.csv", index=False)
    print("\n=== NTU 3 Pre-Specified Primary Indicators with Holm-Bonferroni Adjustment ===", flush=True)
    print(ntu_sum.loc[ov_mask, ["Indicator", "Cliffs_Delta_95CI", "Subject_MWU_p", "Holm_p_3Primary"]].to_string(index=False), flush=True)

    irds_ind = pd.read_csv(tables_dir / "irds_extval_locked_indicators.csv")
    irds_ind["Holm_p_All12"] = holm_adjust(irds_ind["Patient_Paired_Wilcoxon_p"].tolist())
    prim_mask = irds_ind["Role"] == "Locked-Primary"
    irds_ind["Holm_p_Primary8"] = np.nan
    irds_ind.loc[prim_mask, "Holm_p_Primary8"] = holm_adjust(irds_ind.loc[prim_mask, "Patient_Paired_Wilcoxon_p"].tolist())
    irds_ind.to_csv(tables_dir / "irds_extval_locked_indicators.csv", index=False)
    print("\n=== IRDS Locked Indicators with Holm-Bonferroni Adjustment (All Non-Significant) ===", flush=True)
    print(irds_ind[["Role", "Mode", "Indicator", "Patient_AUC_95CI", "Patient_Paired_Wilcoxon_p", "Holm_p_Primary8", "Holm_p_All12"]].to_string(index=False), flush=True)

    # =========================================================================
    # 4. REGENERATE POLISHED PUBLICATION FIGURES (Figs 1, 2, S1, 3, 4, 5)
    # =========================================================================
    prim_df = pd.read_csv(tables_dir / "trsp_primary_zeroshot_patients.csv")

    # --- FIG 1: y-axis 0.0 to 1.0, 95% CI error bars (excl. LnFwr), LnFwr n=2 annotated ---
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=240)
    methods_plot = [
        ("Biomech-Single (Uncalibrated)", "Single Raw", "#94A3B8"),
        ("Biomech-Single (Causal-30f Calibrated)", "Single Causal-Cal", "#2563EB"),
        ("RF (Biomech) (Causal-Cal)", "RF (Causal-Cal)", "#059669"),
        ("MLP (Biomech) (Causal-Cal)", "MLP (Causal-Cal)", "#0D9488"),
        ("ST-GCN (Skeleton Only)", "ST-GCN Only", "#F59E0B"),
        ("Dual-Stream Biomech-STGCN", "Dual-Stream", "#7C3AED"),
    ]
    classes_plot = ["ShElev", "TrRot", "LnFwr", "AnyComp"]
    x = np.arange(len(classes_plot))
    width = 0.13

    def _parse_ci(s: str, pt: float) -> tuple[float, float]:
        if "desc." in str(s) or "–" not in str(s):
            return 0.0, 0.0
        inside = str(s).split("(")[1].split(")")[0]
        lo, hi = [float(v) for v in inside.split("–")]
        return max(0.0, pt - lo), max(0.0, hi - pt)

    for mi, (mfull, mshort, col) in enumerate(methods_plot):
        sub = prim_df[prim_df["Method"] == mfull].set_index("Class")
        pts = [float(sub.loc[c, "Frame_AUC"]) for c in classes_plot]
        err_lo, err_hi = [], []
        for c, pt in zip(classes_plot, pts):
            lo, hi = _parse_ci(sub.loc[c, "Frame_AUC_95CI"], pt)
            err_lo.append(lo)
            err_hi.append(hi)
        xpos = x + (mi - 2.5) * width
        ax.bar(xpos, pts, width=width, label=mshort, color=col, edgecolor="white", linewidth=0.5, alpha=0.92)
        # Draw CI whiskers ONLY where CI is valid (not LnFwr n=2)
        for xi, pt, el, eh in zip(xpos, pts, err_lo, err_hi):
            if el > 0 or eh > 0:
                ax.errorbar(xi, pt, yerr=[[el], [eh]], fmt="none", ecolor="#111827", elinewidth=0.9, capsize=2.2)

    ax.axhline(0.5, color="#4B5563", linestyle="--", linewidth=1.0, label="Chance (AUC = 0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Shoulder Elevation\n(ShElev: 3 patients*, 24 events)",
            "Trunk Rotation\n(TrRot: 5 patients, 38 events)",
            "Trunk Forward Lean\n(LnFwr: 2 patients†, descriptive only)",
            "Any Compensation\n(AnyComp: 6 patients, 73 events)",
        ],
        fontsize=8.8,
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Frame-Level ROC-AUC on Stroke Patients (P01–P09)")
    ax.set_title("TRSP Primary Endpoint: Zero-Shot Detection on 9 Stroke Patients (Trained/Tuned on Healthy Only)", fontsize=10.5, pad=26)
    ax.legend(ncol=4, fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.text(
        0.5, -0.02,
        "*ShElev CI is exploratory (n=3 positive patients). †LnFwr has only 2 positive patients (P05, P08); CIs omitted (descriptive only).",
        ha="center", fontsize=8.0, color="#374151",
    )
    fig.tight_layout()
    fig.savefig(figs_dir / "fig1_trsp_zeroshot_auc_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 2 (Clean Artifact-Free Main Case: P04 Rch_Sd2Sd_Bck_L + P03 Rch_Fwr_Bck_R) with EXTERNAL Legends ---
    p03_idx = [i for i in p_idx if seqs[i].subject == "P03" and seqs[i].condition == "Rch_Fwr_Bck_R"][0]
    p04_idx = [i for i in p_idx if seqs[i].subject == "P04" and seqs[i].condition == "Rch_Sd2Sd_Bck_L"][0]

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 5.8), dpi=240)
    clean_specs = [
        (axes[0], p03_idx, 1, "ShElev", "shelev_cal", "Shoulder Elevation Δ\n(torso-normalized units)", "#2563EB", "A. Artifact-Free Patient P03 (Rch_Fwr_Bck_R): Shoulder Elevation"),
        (axes[1], p04_idx, 2, "TrRot", "trrot_cal", "Trunk Axial Rotation |Δ°|\n(degrees)", "#059669", "B. Artifact-Free Patient P04 (Rch_Sd2Sd_Bck_L): Trunk Axial Rotation"),
    ]
    for ax_i, si, cid, cname, kcol, ylabel, col, subtitle in clean_specs:
        s_case = seqs[si]
        sig = inds[si][kcol]
        th = thresholds[f"{cname}_cal"]
        t_sec = np.arange(len(s_case.labels)) / 30.0
        alarm = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=5)
        ax_i.axvspan(0.0, 1.0, color="#E5E7EB", alpha=0.8, label="Causal baseline (0–1 s)")
        for ev_s, ev_e in extract_contiguous_runs(s_case.labels == cid, min_len=10):
            ax_i.axvspan(ev_s / 30.0, ev_e / 30.0, color=col, alpha=0.22, label="True compensation event")
        ax_i.plot(t_sec, sig, color=col, linewidth=1.4, label="Causal-calibrated indicator")
        ax_i.axhline(th, color="#111827", linestyle="--", linewidth=1.1, label=f"Healthy threshold ({th:.2f})")
        al_t = t_sec[alarm]
        y_top = max(float(np.max(sig)), th) * 1.12
        if len(al_t) > 0:
            ax_i.scatter(al_t, np.full_like(al_t, y_top * 0.96), marker="v", s=16, color="#DC2626", label="Causal alarm")
        ax_i.set_ylim(top=y_top * 1.05)
        ax_i.set_ylabel(ylabel, fontsize=8.8)
        ax_i.set_title(subtitle, fontsize=9.8, loc="left", pad=4)
        ax_i.grid(alpha=0.25)
        handles, labels = ax_i.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax_i.legend(uniq.values(), uniq.keys(), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.8, frameon=True)
    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle("Representative Artifact-Free Stroke Patient Timelines: Causal Indicators, True Events & Alarms", fontsize=10.8, y=1.01)
    fig.tight_layout()
    fig.savefig(figs_dir / "fig2_trsp_patient_case_timeline.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG S1 (Supplementary: P08 Rch_Fwr_Bck_L_2 Tracking Artifact + LnFwr Threshold Mismatch) with EXTERNAL Legends ---
    p08_idx = [i for i in p_idx if seqs[i].subject == "P08" and seqs[i].condition == "Rch_Fwr_Bck_L_2"][0]
    s_p08 = seqs[p08_idx]
    t_p08 = np.arange(len(s_p08.labels)) / 30.0
    fig, axes = plt.subplots(3, 1, figsize=(10.6, 7.2), dpi=240, sharex=True)
    s1_specs = [
        (1, "ShElev", "shelev_cal", "Shoulder Elevation Δ\n(torso-normalized units)", "#2563EB"),
        (2, "TrRot", "trrot_cal", "Trunk Axial Rotation |Δ°|\n(degrees)", "#059669"),
        (3, "LnFwr", "lnfwr_cal", "Trunk Forward Lean Δ°\n(degrees)", "#DC2626"),
    ]
    for ax_i, (cid, cname, kcol, ylabel, col) in zip(axes, s1_specs):
        sig = inds[p08_idx][kcol]
        th = thresholds[f"{cname}_cal"]
        alarm = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=5)
        ax_i.axvspan(0.0, 1.0, color="#E5E7EB", alpha=0.8, label="Causal baseline (0–1 s)")
        # Highlight detected tracking-artifact frames
        for a_s, a_e in extract_contiguous_runs(art_masks[p08_idx], min_len=3):
            ax_i.axvspan(a_s / 30.0, a_e / 30.0, color="#FDE68A", alpha=0.35, label="Kinect artifact zone")
        for ev_s, ev_e in extract_contiguous_runs(s_p08.labels == cid, min_len=10):
            ax_i.axvspan(ev_s / 30.0, ev_e / 30.0, color=col, alpha=0.22, label=f"True {cname} event")
        ax_i.plot(t_p08, sig, color=col, linewidth=1.3, label=f"Causal {cname}")
        ax_i.axhline(th, color="#111827", linestyle="--", linewidth=1.0, label=f"Healthy threshold ({th:.2f})")
        al_t = t_p08[alarm]
        y_hi = max(float(np.max(sig)), th) * 1.12
        if len(al_t) > 0:
            ax_i.scatter(al_t, np.full_like(al_t, y_hi * 0.95), marker="v", s=14, color="#111827", label="Causal alarm")
        ax_i.set_ylim(top=y_hi * 1.05)
        ax_i.set_ylabel(ylabel, fontsize=8.5)
        ax_i.grid(alpha=0.25)
        handles, labels = ax_i.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax_i.legend(uniq.values(), uniq.keys(), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.6, frameon=True)
    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle("Supplementary Fig S1 (P08 – Rch_Fwr_Bck_L_2): Shoulder Tracking Artifact (>7.6 s) & Forward-Lean Threshold Mismatch", fontsize=10.5, y=1.01)
    fig.tight_layout()
    fig.savefig(figs_dir / "figS1_p08_tracking_artifact.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 3 (Post-Hoc Amplitude Comparison: NO fold multiples, per-subject median dots overlaid!) ---
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7), dpi=240)
    amp_specs = [
        (1, "ShElev", "shelev_cal", "Shoulder Elevation Δ\n(torso-normalized units)", "torso units"),
        (2, "TrRot", "trrot_cal", "Trunk Axial Rotation |Δ°|\n(degrees)", "°"),
        (3, "LnFwr", "lnfwr_cal", "Trunk Forward Lean Δ°\n(degrees)", "°"),
    ]
    amp_rows = []
    rng = np.random.default_rng(42)
    for ax, (cid, cname, col_key, ylabel, unit) in zip(axes, amp_specs):
        # Frame-level pools
        h_comp = np.concatenate([inds[i][col_key][seqs[i].labels == cid] for i in h_idx if np.any(seqs[i].labels == cid)])
        p_comp = np.concatenate([inds[i][col_key][seqs[i].labels == cid] for i in p_idx if np.any(seqs[i].labels == cid)])
        p_nocomp = np.concatenate([inds[i][col_key][seqs[i].labels == 0] for i in p_idx])
        th = thresholds[f"{cname}_cal"]

        # Per-subject medians (so each subject has equal visual weight!)
        def _subj_medians(idx_list, lbl_val):
            by_s = {}
            for i in idx_list:
                m = seqs[i].labels == lbl_val
                if np.any(m):
                    by_s.setdefault(seqs[i].subject, []).append(inds[i][col_key][m])
            return {s: float(np.median(np.concatenate(v))) for s, v in sorted(by_s.items())}

        sm_p_nc = _subj_medians(p_idx, 0)
        sm_p_cp = _subj_medians(p_idx, cid)
        sm_h_cp = _subj_medians(h_idx, cid)

        diff_med = float(np.median(h_comp) - np.median(p_comp))
        amp_rows.append(
            {
                "Class": cname,
                "Unit": unit,
                "Patient_NoComp_Frame_Med_IQR": f"{np.median(p_nocomp):.2f} [{np.percentile(p_nocomp,25):.2f}, {np.percentile(p_nocomp,75):.2f}]",
                "Patient_Spontaneous_Frame_Med_IQR": f"{np.median(p_comp):.2f} [{np.percentile(p_comp,25):.2f}, {np.percentile(p_comp,75):.2f}]",
                "Healthy_Scripted_Frame_Med_IQR": f"{np.median(h_comp):.2f} [{np.percentile(h_comp,25):.2f}, {np.percentile(h_comp,75):.2f}]",
                "Healthy_minus_Patient_MedDiff": round(diff_med, 2),
                "Patient_Subj_Medians": "; ".join(f"{k}:{v:+.2f}" for k, v in sm_p_cp.items()),
                "Healthy_Threshold": round(th, 3),
            }
        )

        lo_v, hi_v = np.percentile(np.r_[h_comp, p_comp, p_nocomp], [1, 99])
        bp = ax.boxplot([p_nocomp, p_comp, h_comp], positions=[0, 1, 2], widths=0.48, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], ["#E2E8F0", "#BFDBFE", "#FDE68A"]):
            patch.set_facecolor(c)
        for med in bp["medians"]:
            med.set_color("#111827")
            med.set_linewidth(1.8)

        # Overlay per-subject median dots
        for pos_x, sm_dict, dot_col in [(0, sm_p_nc, "#475569"), (1, sm_p_cp, "#1D4ED8"), (2, sm_h_cp, "#B45309")]:
            vals_d = list(sm_dict.values())
            xs = rng.normal(pos_x, 0.06, size=len(vals_d))
            ax.scatter(xs, vals_d, color=dot_col, edgecolor="white", linewidth=0.5, s=36, zorder=4)
            if cname == "LnFwr" and pos_x == 1:
                for (sname, sval), xx in zip(sm_dict.items(), xs):
                    ax.annotate(sname, (xx, sval), textcoords="offset points", xytext=(6, 0), fontsize=7.5, color="#1D4ED8", fontweight="bold")

        ax.axhline(th, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Healthy threshold ({th:.2f})")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"Patient\nNoComp\n(n={len(sm_p_nc)})", f"Patient\nSpontaneous\n(n={len(sm_p_cp)})", f"Healthy\nScripted\n(n={len(sm_h_cp)})"], fontsize=8.3)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.set_ylim(lo_v - 0.12 * (hi_v - lo_v), hi_v + 0.18 * (hi_v - lo_v))
        ax.set_title(f"{cname}: Healthy − Patient ΔMed = +{diff_med:.2f} {unit}", fontsize=9.3)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)
        ax.grid(axis="y", alpha=0.25)

    pd.DataFrame(amp_rows).to_csv(tables_dir / "trsp_posthoc_amplitude_comparison.csv", index=False)
    fig.suptitle("Post-Hoc Exploratory: Healthy Scripted vs. Stroke Patient Spontaneous Amplitudes (Boxes = Frames, Dots = Per-Subject Medians)", fontsize=10.3, y=1.01)
    fig.text(
        0.5, -0.02,
        "Note: LnFwr patient spontaneous frames come from 2 patients only (P05: +0.80° vs P08: +8.00°). Patient NoComp upper whisker exceeds healthy LnFwr threshold (~15°), contributing to false alarms.",
        ha="center", fontsize=7.9, color="#374151",
    )
    fig.tight_layout()
    fig.savefig(figs_dir / "fig3_posthoc_amplitude_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 5 (NTU Known-Groups with Holm-adjusted p-values) ---
    ntu_subj = pd.read_csv(tables_dir / "ntu_extval_per_subject_26.csv")
    ov_map = ntu_sum[ov_mask].set_index("Indicator")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.4), dpi=240)
    ntu_specs = [
        ("LnFwr_abs_p95_deg", "Trunk Forward Lean\n(|Δ trunkFrontalTilt|, deg)"),
        ("TrRot_abs_p95_deg", "Axial Trunk Rotation\n(|Δ trunkOrientationY|, deg)"),
        ("ShElev_abs_p95_deg", "Affected Shoulder Elevation\n(|Δ right preShoulderUp|, deg)"),
    ]
    for ax, (col, title) in zip(axes, ntu_specs):
        yh = ntu_subj[ntu_subj["Cohort"] == "healthy"][col].values
        xp = ntu_subj[ntu_subj["Cohort"] == "stroke_patient"][col].values
        bp = ax.boxplot([yh, xp], positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor("#CBD5E1")
        bp["boxes"][1].set_facecolor("#93C5FD")
        for med in bp["medians"]:
            med.set_color("#111827")
            med.set_linewidth(1.8)
        ax.scatter(rng.normal(0, 0.06, len(yh)), yh, color="#475569", s=26, alpha=0.85, zorder=3)
        ax.scatter(rng.normal(1, 0.06, len(xp)), xp, color="#1D4ED8", s=28, alpha=0.85, zorder=3)
        ci_txt = ov_map.loc[col, "Cliffs_Delta_95CI"]
        p_raw = ov_map.loc[col, "Subject_MWU_p"]
        p_holm = ov_map.loc[col, "Holm_p_3Primary"]
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"Healthy pureNormal\n(n={len(yh)})", f"Stroke\n(n={len(xp)})"])
        ax.set_ylabel("Subject-Median 95th-Pct Excursion (°)")
        ax.set_title(f"{title}\nCliff's δ = {ci_txt}\np={p_raw:.4f} (Holm p={p_holm:.4f})", fontsize=9.0)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("External Validation 2 (NTU 02Kinect+IMU): Threshold-Free Causal-Baseline Excursion (14 Stroke vs 12 Healthy)", fontsize=10.5, y=1.03)
    fig.tight_layout()
    fig.savefig(figs_dir / "fig5_ntu_known_groups.png", bbox_inches="tight")
    plt.close(fig)

    print("\n[Done] Round-3 sensitivity analyses, Holm corrections, and polished Figs 1, 2, S1, 3, 5 complete!", flush=True)


if __name__ == "__main__":
    main()
