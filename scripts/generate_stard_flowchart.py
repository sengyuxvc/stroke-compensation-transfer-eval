"""Generate publication-grade STARD 2015 participant & data flow diagram across TRSP, NTU, and IRDS."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def draw_box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.2, fontsize=8.4, bold_first=False, tc="#0F172A"):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        title_offset = h * 0.28 if len(lines) >= 4 else h * 0.23
        body_offset = -h * 0.14 if len(lines) >= 4 else -h * 0.14
        ax.text(x, y + title_offset, lines[0], ha="center", va="center", fontsize=fontsize + 0.35, fontweight="bold", color=tc, zorder=4)
        ax.text(x, y + body_offset, "\n".join(lines[1:]), ha="center", va="center", fontsize=fontsize - 0.15, color=tc, zorder=4, linespacing=1.25)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=tc, zorder=4, linespacing=1.25)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=color, lw=1.35),
        zorder=2,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 8.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cols = [0.172, 0.500, 0.828]
    headers = [
        ("PRIMARY COHORT\nTRSP (Dolatabadi 2017; Zhi 2018)", "#1E3A8A", "#EFF6FF"),
        ("CORROBORATING COHORT 1\nNTU Repetitive Mocap (Jatesiktat 2022)", "#7C2D12", "#FFF7ED"),
        ("CORROBORATING COHORT 2\nIntelliRehabDS / IRDS (Miron 2021)", "#065F46", "#ECFDF5"),
    ]
    for cx, (htxt, ec, fc) in zip(cols, headers):
        draw_box(ax, cx, 0.945, 0.296, 0.068, htxt, fc=fc, ec=ec, lw=1.6, fontsize=8.8, bold_first=True, tc=ec)

    # --- COLUMN 1: TRSP (Primary + D9 Split) ---
    c1 = cols[0]
    draw_box(ax, c1, 0.815, 0.292, 0.095,
             "Raw Archive\n19 subjects (10 healthy, 9 stroke)\nContains byte-identical trees:\ndata_new/ & robot/data_new/",
             fc="#FFFFFF", ec="#64748B", bold_first=True)
    draw_arrow(ax, c1, 0.766, c1, 0.720)
    draw_box(ax, c1, 0.676, 0.292, 0.072,
             "Excluded Duplicate Files\nRemoved robot/data_new/ copy\n(0 subjects excluded)",
             fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D", bold_first=True)
    draw_arrow(ax, c1, 0.638, c1, 0.592)
    draw_box(ax, c1, 0.535, 0.292, 0.098,
             "Healthy Controls (H01–H10)\n10 subjects · 115 seqs · 49,910 frames\nUsed STRICTLY for training &\nYouden's J threshold locking (721707c)",
             fc="#F1F5F9", ec="#475569", bold_first=True)
    draw_arrow(ax, c1, 0.484, c1, 0.438)
    draw_box(ax, c1, 0.345, 0.292, 0.165,
             "Zero-Shot Evaluation: Stroke (P01–P09)\n9 patients · 34 seqs · 20,935 frames\n• ShElev: 3 pts (24 events ≥10f)\n• TrRot: 5 pts (38 events ≥10f)\n• LnFwr: 2 pts (11 events, desc.)\n• AnyComp: 6 pts (73 ev); 3 NoComp-only",
             fc="#DBEAFE", ec="#1D4ED8", lw=1.5, tc="#1E3A8A", bold_first=True)
    draw_arrow(ax, c1, 0.260, c1, 0.214)
    draw_box(ax, c1, 0.125, 0.292, 0.155,
             "Deviation D9 Calibration Split (8e330cd)\nDeterministic alphabetical seq[0] per patient:\n• CAL: 9 seqs (4,731 f; 5.6–23.8 s NoComp)\n→ EVAL: 25 seqs (16,204 f; 0 overlap)\n• EVAL pos: TrRot 5/36, ShElev 3/16, LnFwr 1/4",
             fc="#EDE9FE", ec="#6D28D9", lw=1.6, tc="#4C1D95", bold_first=True)

    # --- COLUMN 2: NTU (Corroborating Cohort 1) ---
    c2 = cols[1]
    draw_box(ax, c2, 0.815, 0.292, 0.095,
             "Raw Multi-System Archive\n26 subjects (14 stroke, 12 healthy)\n3 capture systems; 4 tasks:\nCOMB, RECT, POUR, TAP (code TAB)",
             fc="#FFFFFF", ec="#64748B", bold_first=True)
    draw_arrow(ax, c2, 0.766, c2, 0.720)
    draw_box(ax, c2, 0.676, 0.292, 0.072,
             "System & Session Exclusions\n• 01KinectAlone & 03Marker (0 tilt)\n• 96 mixAbnormal/ sessions (12 healthy)",
             fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D", bold_first=True)
    draw_arrow(ax, c2, 0.638, c2, 0.592)
    draw_box(ax, c2, 0.535, 0.292, 0.098,
             "02Kinect+IMU Healthy pureNormal\n12 subjects (age 25–59 yrs; 7 F)\nNormal-pace (normal) & varied-pace (normalV)\n(30.0 Hz from kTime timestamps)",
             fc="#F1F5F9", ec="#475569", bold_first=True)
    draw_arrow(ax, c2, 0.484, c2, 0.415)
    draw_box(ax, c2, 0.305, 0.292, 0.195,
             "Corroborating Cohort 1: NTU Known-Groups\n14 stroke (44–86 yrs) vs. 12 healthy (N = 26)\nRetained 228 / 324 total sessions\n• 3 locked primary indicators (c010045)\n• Threshold-free 95th-pct excursions\n• Cliff's δ + MWU + Holm adj. (Suppl. Fig. S3)",
             fc="#FFEDD5", ec="#C2410C", lw=1.5, tc="#7C2D12", bold_first=True)

    # --- COLUMN 3: IRDS (Corroborating Cohort 2) ---
    c3 = cols[2]
    draw_box(ax, c3, 0.815, 0.292, 0.095,
             "Raw Simplified/ Archive\n30 raw subject IDs · 2,589 trials\n16 patient IDs (201–207, 209–217)\n+ 14 healthy (101–107, 301–307)",
             fc="#FFFFFF", ec="#64748B", bold_first=True)
    draw_arrow(ax, c3, 0.766, c3, 0.720)
    draw_box(ax, c3, 0.676, 0.292, 0.072,
             "Exclusions (Per Dataset Docs)\n• Subject 217 interrupted (61 trials)\n• CorrectLabel = 3 ambiguous (12 trials)",
             fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D", bold_first=True)
    draw_arrow(ax, c3, 0.638, c3, 0.592)
    draw_box(ax, c3, 0.535, 0.292, 0.098,
             "Healthy Controls (Descriptive Only)\n14 subjects · 1,406 trials\nOnly 7 incorrect trials (0.5%);\nNEVER pooled into validation AUC",
             fc="#F1F5F9", ec="#475569", bold_first=True)
    draw_arrow(ax, c3, 0.484, c3, 0.415)
    draw_box(ax, c3, 0.305, 0.292, 0.195,
             "Corroborating Cohort 2: IRDS Mixed Rehab\n15 patients (201–207, 209–216); 1,110 trials\n596 correct, 514 incorrect (generic error)\n• 5 stroke, 5 SCI, 1 TBI, 1 neuro, 3 ortho\n• Locked indicators (721707c); Wilcoxon + Holm\n• Full results in Supplementary Table S3",
             fc="#D1FAE5", ec="#047857", lw=1.5, tc="#064E3B", bold_first=True)

    fig.text(
        0.5, 0.012,
        "Note: All analyses used exclusively publicly available, de-identified datasets (zero synthetic data).\n"
        "IRDS ID 208 is absent from the published archive; excluding interrupted Subject 217 yields the 15 complete patients (29 subjects) reported by Miron et al. (2021).",
        ha="center", fontsize=8.2, color="#334155",
    )
    out = PROJECT_ROOT / "outputs/figures/Figure1_stard_flow.png"
    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.995])
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
