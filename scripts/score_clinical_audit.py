"""Score completed two-therapist blinded clinical audit (Cohen's kappa, per-class breakdown & sensitivity).

Usage (after two therapists fill out outputs/clinical_audit/blinded_rating_sheet.csv):
    python3 scripts/score_clinical_audit.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def summarize_subset(df: pd.DataFrame, label: str) -> list[dict]:
    r1 = df["Rater1_AnyComp_0or1"].astype(int)
    r2 = df["Rater2_AnyComp_0or1"].astype(int)
    t1 = df["Rater1_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str)
    t2 = df["Rater2_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str)

    kappa_any = float(cohen_kappa_score(r1, r2))
    kappa_type = float(cohen_kappa_score(t1, t2))
    pct_agree_any = float(100.0 * (r1 == r2).mean())
    pct_agree_type = float(100.0 * (t1 == t2).mean())

    print(f"\n=== {label} (n={len(df)}) ===")
    print(f"Inter-rater Cohen's kappa (Any Compensation): {kappa_any:.3f} (Raw agreement: {pct_agree_any:.1f}%)")
    print(f"Inter-rater Cohen's kappa (4-Class Type):     {kappa_type:.3f} (Raw agreement: {pct_agree_type:.1f}%)")

    rows = [
        {
            "Scope": label,
            "Source_Type": "Overall",
            "Target_Class": "All",
            "N_Clips": len(df),
            "Consensus_Comp_N": int(((r1 == 1) & (r2 == 1)).sum()),
            "Consensus_Comp_pct": round(float(100.0 * ((r1 == 1) & (r2 == 1)).mean()), 1),
            "Consensus_ExactClass_N": int(((t1 == df["Target_Class"]) & (t2 == df["Target_Class"])).sum()),
            "Consensus_NoComp_N": int(((r1 == 0) & (r2 == 0)).sum()),
            "Consensus_NoComp_pct": round(float(100.0 * ((r1 == 0) & (r2 == 0)).mean()), 1),
            "AtLeastOne_Comp_N": int(((r1 == 1) | (r2 == 1)).sum()),
            "Kappa_Any": round(kappa_any, 3),
            "Kappa_4Class": round(kappa_type, 3),
        }
    ]

    for stype in ["FalseAlarm", "TruePositive"]:
        g = df[df["Source_Type"] == stype]
        gr1 = g["Rater1_AnyComp_0or1"].astype(int)
        gr2 = g["Rater2_AnyComp_0or1"].astype(int)
        gt1 = g["Rater1_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str)
        gt2 = g["Rater2_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str)
        c_pos = (gr1 == 1) & (gr2 == 1)
        c_exact = (gt1 == g["Target_Class"]) & (gt2 == g["Target_Class"])
        c_neg = (gr1 == 0) & (gr2 == 0)
        any1 = (gr1 == 1) | (gr2 == 1)
        print(
            f"  {stype:12s} (n={len(g):2d}): Consensus Comp = {c_pos.sum()}/{len(g)} ({100*c_pos.mean():.1f}%), "
            f"Exact-Class Consensus = {c_exact.sum()}/{len(g)}, Consensus NoComp = {c_neg.sum()}/{len(g)} ({100*c_neg.mean():.1f}%), "
            f"At-least-1 Rater = {any1.sum()}/{len(g)}"
        )
        rows.append(
            {
                "Scope": label,
                "Source_Type": stype,
                "Target_Class": "All",
                "N_Clips": len(g),
                "Consensus_Comp_N": int(c_pos.sum()),
                "Consensus_Comp_pct": round(float(100.0 * c_pos.mean()), 1),
                "Consensus_ExactClass_N": int(c_exact.sum()),
                "Consensus_NoComp_N": int(c_neg.sum()),
                "Consensus_NoComp_pct": round(float(100.0 * c_neg.mean()), 1),
                "AtLeastOne_Comp_N": int(any1.sum()),
                "Kappa_Any": np.nan,
                "Kappa_4Class": np.nan,
            }
        )
        for cls in ["ShElev", "TrRot", "LnFwr"]:
            gc = g[g["Target_Class"] == cls]
            if len(gc) == 0:
                continue
            cr1 = gc["Rater1_AnyComp_0or1"].astype(int)
            cr2 = gc["Rater2_AnyComp_0or1"].astype(int)
            ct1 = gc["Rater1_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str)
            ct2 = gc["Rater2_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str)
            cc_pos = (cr1 == 1) & (cr2 == 1)
            cc_exact = (ct1 == cls) & (ct2 == cls)
            cc_neg = (cr1 == 0) & (cr2 == 0)
            c_any1 = (cr1 == 1) | (cr2 == 1)
            print(
                f"    - {cls:6s} (n={len(gc)}): Consensus Comp = {cc_pos.sum()}/{len(gc)} ({100*cc_pos.mean():.1f}%), "
                f"Exact-Class = {cc_exact.sum()}/{len(gc)}, Consensus NoComp = {cc_neg.sum()}/{len(gc)}"
            )
            rows.append(
                {
                    "Scope": label,
                    "Source_Type": stype,
                    "Target_Class": cls,
                    "N_Clips": len(gc),
                    "Consensus_Comp_N": int(cc_pos.sum()),
                    "Consensus_Comp_pct": round(float(100.0 * cc_pos.mean()), 1),
                    "Consensus_ExactClass_N": int(cc_exact.sum()),
                    "Consensus_NoComp_N": int(cc_neg.sum()),
                    "Consensus_NoComp_pct": round(float(100.0 * cc_neg.mean()), 1),
                    "AtLeastOne_Comp_N": int(c_any1.sum()),
                    "Kappa_Any": np.nan,
                    "Kappa_4Class": np.nan,
                }
            )
    return rows


def main() -> None:
    audit_dir = PROJECT_ROOT / "outputs/clinical_audit"
    tables_dir = PROJECT_ROOT / "outputs/tables"
    sheet = pd.read_csv(audit_dir / "blinded_rating_sheet.csv")
    key = pd.read_csv(audit_dir / "SEALED_ANSWER_KEY.csv")
    df = key.merge(sheet, on="Clip_ID")

    if df["Rater1_AnyComp_0or1"].isna().any() or df["Rater2_AnyComp_0or1"].isna().any():
        raise ValueError("Please complete all Rater1 and Rater2 entries in blinded_rating_sheet.csv first.")

    df["Rater1_AnyComp_0or1"] = df["Rater1_AnyComp_0or1"].astype(int)
    df["Rater2_AnyComp_0or1"] = df["Rater2_AnyComp_0or1"].astype(int)
    df["Consensus_Comp"] = ((df["Rater1_AnyComp_0or1"] == 1) & (df["Rater2_AnyComp_0or1"] == 1)).astype(int)
    df["Consensus_NoComp"] = ((df["Rater1_AnyComp_0or1"] == 0) & (df["Rater2_AnyComp_0or1"] == 0)).astype(int)
    df["Consensus_ExactClass"] = (
        (df["Rater1_Type_NoComp_ShElev_TrRot_LnFwr"] == df["Target_Class"])
        & (df["Rater2_Type_NoComp_ShElev_TrRot_LnFwr"] == df["Target_Class"])
    ).astype(int)

    # Identify clips independently flagged by BOTH raters as out-of-frame / ungradable
    n1 = df["Rater1_Notes"].fillna("").astype(str)
    n2 = df["Rater2_Notes"].fillna("").astype(str)
    ungradable = (n1.str.contains("超出画面|无法辨认|范围有误")) & (n2.str.contains("超出画面|无法辨认|范围有误"))
    df["Dual_Flagged_Ungradable"] = ungradable.astype(int)

    summary_rows = summarize_subset(df, "Primary_All_24_Clips")
    if ungradable.any():
        bad_ids = df.loc[ungradable, "Clip_ID"].tolist()
        print(f"\n[Note] Dual-flagged ungradable/out-of-frame clip(s): {bad_ids}")
        summary_rows.extend(summarize_subset(df[~ungradable].copy(), "Sensitivity_Gradable_23_Clips"))

    pd.DataFrame(summary_rows).to_csv(tables_dir / "trsp_posthoc_clinical_audit_summary.csv", index=False)
    df.to_csv(tables_dir / "trsp_posthoc_clinical_audit_details.csv", index=False)
    print(f"\n[Saved] {tables_dir / 'trsp_posthoc_clinical_audit_summary.csv'}")
    print(f"[Saved] {tables_dir / 'trsp_posthoc_clinical_audit_details.csv'}")


if __name__ == "__main__":
    main()
