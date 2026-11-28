"""Generate Blinded Stick-Figure Animations for Two-Therapist Clinical Audit (Section 4).

Protocol (Post-Hoc Clinical Audit):
- Samples 12 longest false-alarm episodes occurring in NoComp patient segments
  (4 per class: ShElev, TrRot, LnFwr; prioritizing P01, P06, P07 and other patients)
  + 12 ground-truth true-positive compensation episodes (4 per class) = 24 randomized clips.
- Renders dual-view (Front X-Y + Side Z-Y + Top X-Z) 3D stick-figure GIFs at 15 fps
  with ZERO labels or alarm markers visible to raters.
- Outputs:
  * outputs/clinical_audit/clips/CLIP_001.gif ... CLIP_024.gif
  * outputs/clinical_audit/blinded_rating_sheet.csv (for Therapist 1 & Therapist 2)
  * outputs/clinical_audit/SEALED_ANSWER_KEY.csv (do NOT open until rating completes)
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
from matplotlib.animation import FuncAnimation, PillowWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.skeleton_schema import CORE_SKELETON_EDGES
from src.datasets.loaders import load_trsp_sequences
from src.evaluation.event_metrics import apply_causal_debounce, extract_contiguous_runs
from src.features.causal_biomechanics import compute_causal_indicators

# Upper-body + pelvis edges for seated TRSP visualization
SEATED_EDGES = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 4), (4, 5), (5, 6), (6, 7),
    (20, 8), (8, 9), (9, 10), (10, 11),
    (0, 12), (0, 16),
]


def render_stick_figure_gif(coords_clip: np.ndarray, clip_id: str, out_path: Path, step: int = 2) -> None:
    """Render clean 3-view (Front X-Y, Side Z-Y, Top X-Z) blinded stick-figure GIF."""
    # Root-center on SpineBase of frame 0 so trunk motion stays clearly visible!
    c = coords_clip[::step, :21, :].copy()
    origin = c[0:1, 0:1, :]
    c = c - origin

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=110)
    views = [
        (axes[0], 0, 1, "Front View (X–Y)", (-1.2, 1.2), (-0.3, 1.8)),
        (axes[1], 2, 1, "Side View (Z–Y, Left=Forward)", (-1.4, 0.8), (-0.3, 1.8)),
        (axes[2], 0, 2, "Top View (X–Z, Down=Forward)", (-1.2, 1.2), (-1.4, 0.8)),
    ]
    lines_by_ax = []
    scatters = []
    for ax, ix, iy, title, xlim, ylim in views:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
        ax_lines = [ax.plot([], [], color="#1E3A8A", linewidth=2.2)[0] for _ in SEATED_EDGES]
        sc = ax.scatter([], [], color="#DC2626", s=18, zorder=4)
        lines_by_ax.append((ix, iy, ax_lines))
        scatters.append((ix, iy, sc))

    title_txt = fig.suptitle(f"{clip_id} | Blinded Clinical Audit (Frame 0/{len(c)})", fontsize=10)

    def update(fi: int):
        pts = c[fi]
        title_txt.set_text(f"{clip_id} | Blinded Clinical Audit (t = {fi*step/30.0:.2f} s)")
        artists = [title_txt]
        for (ix, iy, ax_lines), (_, _, sc) in zip(lines_by_ax, scatters):
            for ln, (a, b) in zip(ax_lines, SEATED_EDGES):
                ln.set_data([pts[a, ix], pts[b, ix]], [pts[a, iy], pts[b, iy]])
                artists.append(ln)
            sc.set_offsets(np.column_stack([pts[:13, ix], pts[:13, iy]]))
            artists.append(sc)
        return artists

    anim = FuncAnimation(fig, update, frames=len(c), interval=67, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=15))
    plt.close(fig)


def main() -> None:
    audit_dir = PROJECT_ROOT / "outputs/clinical_audit"
    clips_dir = audit_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    with open(PROJECT_ROOT / "outputs/tables/locked_trsp_params.json") as f:
        thresholds = json.load(f)["healthy_thresholds"]

    seqs = [s for s in load_trsp_sequences(PROJECT_ROOT / "data/raw/trsp") if s.cohort == "stroke_patient"]
    inds = [compute_causal_indicators(s.coords, baseline_frames=30) for s in seqs]

    candidates = []
    # Collect longest False Alarms (strictly inside NoComp) and True Positives per class
    for cid, cname, key in [(1, "ShElev", "shelev_cal"), (2, "TrRot", "trrot_cal"), (3, "LnFwr", "lnfwr_cal")]:
        th = thresholds[f"{cname}_cal"]
        fa_list, tp_list = [], []
        for si, s in enumerate(seqs):
            sig = inds[si][key]
            al = apply_causal_debounce((sig >= th).astype(int), min_alarm_frames=5)
            nc = s.labels == 0
            for a_s, a_e in extract_contiguous_runs(al, min_len=10):
                if np.all(nc[a_s:a_e]):
                    fa_list.append({"si": si, "subject": s.subject, "condition": s.condition, "type": "FalseAlarm", "target_class": cname, "start": a_s, "end": a_e, "dur": a_e - a_s})
            for e_s, e_e in extract_contiguous_runs(s.labels == cid, min_len=10):
                tp_list.append({"si": si, "subject": s.subject, "condition": s.condition, "type": "TruePositive", "target_class": cname, "start": e_s, "end": e_e, "dur": e_e - e_s})

        # Select 4 diverse longest false alarms (max 2 per subject) & 4 longest true positives
        fa_list.sort(key=lambda x: x["dur"], reverse=True)
        picked_fa, subj_cnt = [], {}
        for item in fa_list:
            if subj_cnt.get(item["subject"], 0) < 2:
                picked_fa.append(item)
                subj_cnt[item["subject"]] = subj_cnt.get(item["subject"], 0) + 1
            if len(picked_fa) == 4:
                break

        tp_list.sort(key=lambda x: x["dur"], reverse=True)
        picked_tp, subj_cnt2 = [], {}
        for item in tp_list:
            if subj_cnt2.get(item["subject"], 0) < 2:
                picked_tp.append(item)
                subj_cnt2[item["subject"]] = subj_cnt2.get(item["subject"], 0) + 1
            if len(picked_tp) == 4:
                break
        # Backfill if <4 due to only 2 LnFwr patients
        for item in tp_list:
            if len(picked_tp) == 4:
                break
            if item not in picked_tp:
                picked_tp.append(item)

        candidates.extend(picked_fa + picked_tp)

    # Shuffle with fixed seed for blinded presentation
    rng = np.random.default_rng(2026)
    rng.shuffle(candidates)

    key_rows, sheet_rows = [], []
    for idx, item in enumerate(candidates, start=1):
        clip_id = f"CLIP_{idx:03d}"
        s = seqs[item["si"]]
        # Include 15-frame (0.5s) pre/post clinical context around the event
        st = max(0, item["start"] - 15)
        ed = min(len(s.labels), item["end"] + 15)
        # Cap clip length at 120 frames (4s) for crisp therapist review
        if ed - st > 120:
            mid = (item["start"] + item["end"]) // 2
            st = max(0, mid - 60)
            ed = min(len(s.labels), st + 120)

        out_gif = clips_dir / f"{clip_id}.gif"
        render_stick_figure_gif(s.coords[st:ed], clip_id, out_gif, step=2)

        key_rows.append(
            {
                "Clip_ID": clip_id,
                "Source_Type": item["type"],
                "Target_Class": item["target_class"],
                "Subject": item["subject"],
                "Condition": item["condition"],
                "Event_Start_Frame": item["start"],
                "Event_End_Frame": item["end"],
                "Clip_Start_Frame": st,
                "Clip_End_Frame": ed,
            }
        )
        sheet_rows.append(
            {
                "Clip_ID": clip_id,
                "GIF_File": f"clips/{clip_id}.gif",
                "Rater1_AnyComp_0or1": "",
                "Rater1_Type_NoComp_ShElev_TrRot_LnFwr": "",
                "Rater1_Notes": "",
                "Rater2_AnyComp_0or1": "",
                "Rater2_Type_NoComp_ShElev_TrRot_LnFwr": "",
                "Rater2_Notes": "",
            }
        )

    pd.DataFrame(key_rows).to_csv(audit_dir / "SEALED_ANSWER_KEY.csv", index=False)
    pd.DataFrame(sheet_rows).to_csv(audit_dir / "blinded_rating_sheet.csv", index=False)
    print(f"[Clinical Audit Ready] Rendered {len(candidates)} blinded 3-view stick-figure GIFs in {clips_dir}", flush=True)


if __name__ == "__main__":
    main()
