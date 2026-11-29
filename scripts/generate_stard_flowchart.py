"""Generate publication-grade STARD 2015 participant & data flow diagram across TRSP, IRDS, and NTU."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def draw_box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.2, fontsize=8.3, bold_first=False, tc="#0F172A"):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        # Draw title line bold and body normal
        ax.text(x, y + h * 0.24, lines[0], ha="center", va="center", fontsize=fontsize + 0.3, fontweight="bold", color=tc, zorder=4)
        ax.text(x, y - h * 0.14, "\n".join(lines[1:]), ha="center", va="center", fontsize=fontsize - 0.2, color=tc, zorder=4, linespacing=1.28)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=tc, zorder=4, linespacing=1.28)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=color, lw=1.3),
        zorder=2,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(14.5, 7.6), dpi=280)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "STARD 2015 Participant and Data Selection Flow Across the Three Public Rehabilitation Cohorts",
        fontsize=12.5, fontweight="bold", y=0.965, color="#0F172A",
    )

    cols = [0.175, 0.50, 0.825]
    headers = [
        ("COHORT 1 (PRIMARY)\nTRSP (Dolatabadi 2017; Zhi 2018)", "#1E3A8A", "#EFF6FF"),
        ("COHORT 2 (EXTERNAL VALIDATION 1)\nIntelliRehabDS / IRDS (Miron 2021)", "#065F46", "#ECFDF5"),
        ("COHORT 3 (EXTERNAL VALIDATION 2)\nNTU Repetitive Mocap (Jatesiktat 2022)", "#7C2D12", "#FFF7ED"),
    ]
    for cx, (htxt, ec, fc) in zip(cols, headers):
        draw_box(ax, cx, 0.885, 0.295, 0.08, htxt, fc=fc, ec=ec, lw=1.6, fontsize=8.8, bold_first=True, tc=ec)

    # --- COLUMN 1: TRSP ---
    c1 = cols[0]
    draw_box(ax, c1, 0.735, 0.29, 0.11,
             "Raw Archive\n19 subjects (10 healthy, 9 stroke)\nContains byte-identical trees:\ndata_new/ & robot/data_new/",
             fc="#FFFFFF", ec="#64748B", bold_first=True)
    draw_arrow(ax, c1, 0.68, c1, 0.625)
    draw_box(ax, c1, 0.575, 0.29, 0.09,
             "Excluded Duplicate Files\nRemoved robot/data_new/ copy\n(0 subjects excluded)",
             fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D", bold_first=True)
    draw_arrow(ax, c1, 0.53, c1, 0.465)
    draw_box(ax, c1, 0.395, 0.29, 0.13,
             "Healthy Controls (H01–H10)\n10 subjects · 115 seqs · 49,910 frames\nUsed STRICTLY for training &\nYouden's J threshold tuning",
             fc="#F1F5F9", ec="#475569", bold_first=True)
    draw_arrow(ax, c1, 0.33, c1, 0.265)
    draw_box(ax, c1, 0.155, 0.29, 0.21,
             "Primary Evaluation: Stroke (P01–P09)\n9 patients · 34 seqs · 20,935 frames\n• ShElev: 3 pts (24 events ≥10f)\n• TrRot: 5 pts (38 events ≥10f)\n• LnFwr: 2 pts (11 events, desc.)\n• AnyComp: 6 pts (73 ev); 3 NoComp-only",
             fc="#DBEAFE", ec="#1D4ED8", lw=1.5, tc="#1E3A8A", bold_first=True)

    # --- COLUMN 2: IRDS ---
    c2 = cols[1]
    draw_box(ax, c2, 0.735, 0.29, 0.11,
             "Raw Simplified/ Archive\n30 raw subject IDs · 2,589 trials\n16 patient IDs (201–207, 209–217)\n+ 14 healthy (101–107, 301–307)",
             fc="#FFFFFF", ec="#64748B", bold_first=True)
    draw_arrow(ax, c2, 0.68, c2, 0.625)
    draw_box(ax, c2, 0.575, 0.29, 0.095,
             "Exclusions (Per Dataset Docs)\n• Subject 217 interrupted (61 trials)\n• CorrectLabel = 3 ambiguous (12 trials)",
             fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D", bold_first=True)
    draw_arrow(ax, c2, 0.528, c2, 0.465)
    draw_box(ax, c2, 0.395, 0.29, 0.13,
             "Healthy Controls (Descriptive Only)\n14 subjects · 1,406 trials\nOnly 7 incorrect trials (0.5%);\nNEVER pooled into validation AUC",
             fc="#F1F5F9", ec="#475569", bold_first=True)
    draw_arrow(ax, c2, 0.33, c2, 0.265)
    draw_box(ax, c2, 0.155, 0.29, 0.21,
             "ExtVal 1: Mixed Rehab Patients\n15 patients (201–207, 209–216)\n1,110 trials (596 correct, 514 incorrect)\n• 5 stroke, 5 SCI, 1 TBI, 1 neuro, 3 ortho\n• Locked zero-shot indicators (721707c)\n• Subject-level Wilcoxon + Holm adj.",
             fc="#D1FAE5", ec="#047857", lw=1.5, tc="#064E3B", bold_first=True)

    # --- COLUMN 3: NTU ---
    c3 = cols[2]
    draw_box(ax, c3, 0.735, 0.29, 0.11,
             "Raw Multi-System Archive\n26 subjects (14 stroke, 12 healthy)\n3 capture systems; 4 tasks:\nCOMB, RECT, POUR, TAP (code TAB)",
             fc="#FFFFFF", ec="#64748B", bold_first=True)
    draw_arrow(ax, c3, 0.68, c3, 0.625)
    draw_box(ax, c3, 0.575, 0.29, 0.095,
             "System & Session Exclusions\n• 01KinectAlone & 03Marker (0 tilt)\n• 96 mixAbnormal/ sessions (12 healthy)",
             fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D", bold_first=True)
    draw_arrow(ax, c3, 0.528, c3, 0.465)
    draw_box(ax, c3, 0.395, 0.29, 0.13,
             "02Kinect+IMU Healthy pureNormal\n12 subjects (age 25–59 yrs; 7 F)\nRetained from 324 → 228 total sessions\n(30.0 Hz from kTime timestamps)",
             fc="#F1F5F9", ec="#475569", bold_first=True)
    draw_arrow(ax, c3, 0.33, c3, 0.265)
    draw_box(ax, c3, 0.155, 0.29, 0.21,
             "ExtVal 2: Known-Groups (N = 26)\n14 stroke (44–86 yrs) vs 12 healthy\n228 sessions across 4 tasks\n• 3 pre-locked primary indicators (c010045)\n• Threshold-free 95th-pct excursions\n• Cliff's δ + MWU + Holm adj. (N=26)",
             fc="#FFEDD5", ec="#C2410C", lw=1.5, tc="#7C2D12", bold_first=True)

    fig.text(
        0.5, 0.012,
        "Note: All analyses used exclusively publicly available, de-identified datasets (zero synthetic data).\n"
        "IRDS ID 208 is absent from the published archive; excluding interrupted Subject 217 yields the 15 complete patients (29 subjects) reported by Miron et al. (2021).",
        ha="center", fontsize=8.0, color="#334155",
    )
    out = PROJECT_ROOT / "outputs/figures/fig_stard_flow.png"
    plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.94])
    plt.savefig(out, dpi=280)
    plt.close()
    print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
