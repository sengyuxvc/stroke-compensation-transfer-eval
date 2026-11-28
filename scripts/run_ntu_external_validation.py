"""Locked One-Shot External Validation 2: NTU Stroke Kinematic Dataset (Zenodo 6075092).

Strictly implements ANALYSIS_PLAN.md v1.1 Section 3 (locked via Git PRIOR to execution):
- System: `02Kinect+IMU` ONLY (30 Hz verified from kTime ms timestamps).
- Groups: 14 chronic stroke survivors (`unhealthy/`, all right-arm affected)
          vs. 12 healthy controls (`pureNormal/` ONLY, excluding `mixAbnormal/`).
- Threshold-free known-groups comparison (avoiding TRSP unit/algorithm mismatch):
  * Causal personal baseline: first 30 frames (1.0 s) of each session.
  * Per-session summary: 95th percentile of absolute baseline-calibrated excursion
    `|x(t) - median(x[0:30])|` for:
      - Trunk Forward Lean: `trunkFrontalTilt` (deg)
      - Axial Trunk Rotation: `trunkOrientationY` (deg)
      - Shoulder Elevation (affected right arm): `rightSide.preShoulderUp` (deg)
        (plus signed positive lift `p95(x(t) - median(x[0:30]))` as secondary check)
  * Subject-level aggregation: median across the 4 tasks (comb, pour, rect, tab) + per-task breakdown.
  * Inference: Cliff's delta + Subject-Clustered Bootstrap 95% CI (B=2,000) + subject-level MWU (N=26).
- FMA correlation explicitly omitted (verified `FeatureExport_pb2.py` contains no FMA score field).
"""

from __future__ import annotations

import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NTU_ROOT = PROJECT_ROOT / "data/raw/ntu/koonyook-repetitive-mocap-882bb65"
sys.path.insert(0, str(NTU_ROOT))
import FeatureExport_pb2 as pb

TASKS = ["comb", "pour", "rect", "tab"]
BASELINE_FRAMES = 30  # 1.0 s at verified 30 Hz in 02Kinect+IMU


def cliffs_delta(x_patient: np.ndarray, y_healthy: np.ndarray) -> float:
    """Compute Cliff's delta in [-1, 1]; positive = stroke patients > healthy controls."""
    diff = x_patient[:, None] - y_healthy[None, :]
    gt = float(np.sum(diff > 0))
    lt = float(np.sum(diff < 0))
    return (gt - lt) / float(len(x_patient) * len(y_healthy))


def cliffs_delta_bootstrap_ci(
    x_pat: np.ndarray,
    y_hea: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Subject-level bootstrap 95% CI for Cliff's delta."""
    pt = cliffs_delta(x_pat, y_hea)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        xp = rng.choice(x_pat, size=len(x_pat), replace=True)
        yh = rng.choice(y_hea, size=len(y_hea), replace=True)
        vals.append(cliffs_delta(xp, yh))
    return pt, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def parse_session_metrics(proto_path: Path) -> dict[str, float] | None:
    msg = pb.ExportSessionProto()
    msg.ParseFromString(proto_path.read_bytes())
    n = len(msg.frames)
    if n < BASELINE_FRAMES + 10:
        return None

    tf = np.array([fr.trunkFrontalTilt for fr in msg.frames], dtype=np.float32)
    ty = np.array([fr.trunkOrientationY for fr in msg.frames], dtype=np.float32)
    su = np.array([fr.rightSide.preShoulderUp for fr in msg.frames], dtype=np.float32)

    b = slice(0, BASELINE_FRAMES)
    d_tf = np.abs(tf - float(np.median(tf[b])))
    d_ty = np.abs(ty - float(np.median(ty[b])))
    d_su_abs = np.abs(su - float(np.median(su[b])))
    d_su_pos = su - float(np.median(su[b]))

    return {
        "n_frames": int(n),
        "LnFwr_abs_p95_deg": float(np.percentile(d_tf, 95)),
        "TrRot_abs_p95_deg": float(np.percentile(d_ty, 95)),
        "ShElev_abs_p95_deg": float(np.percentile(d_su_abs, 95)),
        "ShElev_pos_p95_deg": float(np.percentile(d_su_pos, 95)),
    }


def main() -> None:
    tables_dir = PROJECT_ROOT / "outputs/tables"
    figs_dir = PROJECT_ROOT / "outputs/figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        git_sha = "uncommitted"
    print(f"[External Validation 2: NTU 02Kinect+IMU] Running under locked commit: {git_sha}", flush=True)

    kin_imu_dir = NTU_ROOT / "02Kinect+IMU"
    session_rows = []
    for task in TASKS:
        for group_folder, cohort in [("pureNormal", "healthy"), ("unhealthy", "stroke_patient")]:
            folder = kin_imu_dir / task / group_folder
            for fpath in sorted(folder.glob("*.ExportSessionProto")):
                sid = fpath.name.split("_")[0]
                m = parse_session_metrics(fpath)
                if m is None:
                    continue
                session_rows.append(
                    {"Commit": git_sha, "Cohort": cohort, "Subject": sid, "Task": task, "File": fpath.name, **m}
                )

    sess_df = pd.DataFrame(session_rows)
    sess_df.to_csv(tables_dir / "ntu_extval_session_level.csv", index=False)

    # Subject-level aggregation (median across all trials of each subject)
    ind_cols = ["LnFwr_abs_p95_deg", "TrRot_abs_p95_deg", "ShElev_abs_p95_deg", "ShElev_pos_p95_deg"]
    subj_df = (
        sess_df.groupby(["Cohort", "Subject"], as_index=False)
        .agg(N_Sessions=("File", "count"), **{c: (c, "median") for c in ind_cols})
        .sort_values(["Cohort", "Subject"])
    )
    subj_df.to_csv(tables_dir / "ntu_extval_per_subject_26.csv", index=False)

    n_pat = int((subj_df["Cohort"] == "stroke_patient").sum())
    n_hea = int((subj_df["Cohort"] == "healthy").sum())
    print(f"[NTU Loaded] Sessions={len(sess_df)} | Stroke Patients={n_pat}, Healthy (pureNormal)={n_hea}", flush=True)

    # Overall known-groups summary + per-task breakdown (subject-level inference ONLY!)
    summary_rows = []
    for scope, df_sub in [("Overall_4Tasks", subj_df)] + [
        (
            f"Task_{t}",
            sess_df[sess_df["Task"] == t]
            .groupby(["Cohort", "Subject"], as_index=False)[ind_cols]
            .median(),
        )
        for t in TASKS
    ]:
        pat = df_sub[df_sub["Cohort"] == "stroke_patient"]
        hea = df_sub[df_sub["Cohort"] == "healthy"]
        for col in ind_cols:
            xp = pat[col].values
            yh = hea[col].values
            cd, lo, hi = cliffs_delta_bootstrap_ci(xp, yh)
            pval = float(mannwhitneyu(xp, yh, alternative="two-sided").pvalue)
            summary_rows.append(
                {
                    "Commit": git_sha,
                    "Scope": scope,
                    "Indicator": col,
                    "Stroke_N": len(xp),
                    "Healthy_N": len(yh),
                    "Stroke_Med_IQR": f"{np.median(xp):.2f} [{np.percentile(xp,25):.2f}, {np.percentile(xp,75):.2f}]",
                    "Healthy_Med_IQR": f"{np.median(yh):.2f} [{np.percentile(yh,25):.2f}, {np.percentile(yh,75):.2f}]",
                    "Cliffs_Delta": round(cd, 3),
                    "Cliffs_Delta_95CI": f"{cd:+.3f} ({lo:+.3f} to {hi:+.3f})",
                    "Subject_MWU_p": round(pval, 4),
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(tables_dir / "ntu_extval_known_groups_summary.csv", index=False)
    print("\n=== NTU External Validation 2 (Overall & Per-Task Known-Groups, Subject-Level N=26) ===", flush=True)
    print(sum_df[sum_df["Scope"] == "Overall_4Tasks"].to_string(index=False), flush=True)

    print("\n=== NTU Per-Subject Table (14 Stroke Patients + 12 Healthy Controls) ===", flush=True)
    print(subj_df.round(2).to_string(index=False), flush=True)

    # Figure 5: NTU Known-Groups Comparison (3 Primary Indicators)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), dpi=220)
    plot_specs = [
        ("LnFwr_abs_p95_deg", "Trunk Forward Lean\n(|Δ trunkFrontalTilt|, deg)"),
        ("TrRot_abs_p95_deg", "Axial Trunk Rotation\n(|Δ trunkOrientationY|, deg)"),
        ("ShElev_abs_p95_deg", "Affected Shoulder Elevation\n(|Δ right preShoulderUp|, deg)"),
    ]
    overall_map = sum_df[sum_df["Scope"] == "Overall_4Tasks"].set_index("Indicator")
    rng = np.random.default_rng(42)
    for ax, (col, title) in zip(axes, plot_specs):
        yh = subj_df[subj_df["Cohort"] == "healthy"][col].values
        xp = subj_df[subj_df["Cohort"] == "stroke_patient"][col].values
        bp = ax.boxplot([yh, xp], positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor("#CBD5E1")
        bp["boxes"][1].set_facecolor("#93C5FD")
        for med in bp["medians"]:
            med.set_color("#111827")
            med.set_linewidth(1.8)
        ax.scatter(rng.normal(0, 0.06, len(yh)), yh, color="#475569", s=26, alpha=0.85, zorder=3)
        ax.scatter(rng.normal(1, 0.06, len(xp)), xp, color="#1D4ED8", s=28, alpha=0.85, zorder=3)
        ci_txt = overall_map.loc[col, "Cliffs_Delta_95CI"]
        p_txt = overall_map.loc[col, "Subject_MWU_p"]
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"Healthy\n(n={len(yh)})", f"Stroke\n(n={len(xp)})"])
        ax.set_ylabel("Subject-Median 95th-Pct Excursion (°)")
        ax.set_title(f"{title}\nCliff's δ = {ci_txt}\n(subject MWU p = {p_txt:.4f})", fontsize=9.2)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("External Validation 2 (NTU 02Kinect+IMU): Threshold-Free Causal-Baseline Excursion (14 Stroke vs 12 Healthy)", fontsize=10.5, y=1.03)
    fig.tight_layout()
    fig.savefig(figs_dir / "fig5_ntu_known_groups.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved Figure] {figs_dir / 'fig5_ntu_known_groups.png'}", flush=True)


if __name__ == "__main__":
    main()
