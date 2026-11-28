"""Score completed two-therapist blinded clinical audit (Cohen's kappa & unlabeled compensation rate).

Usage (after two therapists fill out outputs/clinical_audit/blinded_rating_sheet.csv):
    python3 scripts/score_clinical_audit.py
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    audit_dir = PROJECT_ROOT / "outputs/clinical_audit"
    sheet = pd.read_csv(audit_dir / "blinded_rating_sheet.csv")
    key = pd.read_csv(audit_dir / "SEALED_ANSWER_KEY.csv")
    df = key.merge(sheet, on="Clip_ID")

    if df["Rater1_AnyComp_0or1"].isna().any() or df["Rater2_AnyComp_0or1"].isna().any():
        raise ValueError("Please complete all Rater1 and Rater2 entries in blinded_rating_sheet.csv first.")

    r1 = df["Rater1_AnyComp_0or1"].astype(int)
    r2 = df["Rater2_AnyComp_0or1"].astype(int)
    kappa_any = cohen_kappa_score(r1, r2)
    kappa_type = cohen_kappa_score(
        df["Rater1_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str),
        df["Rater2_Type_NoComp_ShElev_TrRot_LnFwr"].astype(str),
    )
    consensus_pos = (r1 == 1) & (r2 == 1)
    df["Consensus_Comp"] = consensus_pos.astype(int)

    print(f"Inter-rater Cohen's kappa (Any Compensation): {kappa_any:.3f}")
    print(f"Inter-rater Cohen's kappa (4-Class Type):     {kappa_type:.3f}")
    for stype, g in df.groupby("Source_Type"):
        rate = 100.0 * g["Consensus_Comp"].mean()
        print(f"  {stype:14s} (n={len(g)}): Consensus clinician-confirmed compensation = {g['Consensus_Comp'].sum()}/{len(g)} ({rate:.1f}%)")


if __name__ == "__main__":
    main()
