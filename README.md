# Brief Patient-Level Threshold Calibration Did Not Rescue Skeleton-Based Compensation Detection After Stroke

This repository contains the complete analysis code, version-controlled statistical analysis plan, locked biomechanical indicator definitions, Deviation D9 patient-level calibration scripts, blinded clinical audit tools, and verified summary tables for:

> **Brief patient-level threshold calibration did not rescue skeleton-based compensation detection after stroke: healthy-simulation transfer, single-clip calibration, and alarm burden**  
> Can Liu, Jinkui Cao, and Yu Sheng*

Zero synthetic data are generated or used anywhere in this study; all results are computed exclusively from three publicly available, de-identified clinical rehabilitation datasets (**TRSP**, **NTU Repetitive Motion Capture**, and **IntelliRehabDS [IRDS]**).

---

## 1. Public Datasets & Download Instructions

Place the extracted public datasets under `data/raw/` (raw data are not redistributed in this repository; please download directly from the original authors):

1. **TRSP — Toronto Rehab Stroke Pose Dataset** (Primary Cohort; Dolatabadi et al., *PervasiveHealth* 2017, doi:`10.1145/3154862.3154925`; Zhi et al., *IEEE JTEHM* 2018, doi:`10.1109/JTEHM.2017.2780836`)
   - Extract the unique `data_new/` directory (excluding the byte-identical duplicate `robot/data_new/` directory) into `data/raw/trsp/` (`H01–H10`, `P01–P09`).
2. **NTU — Extracted Kinematic Features from Repetitive Upper-Limb Movements** (Corroborating Cohort 1; Jatesiktat et al., Zenodo v1.0.0, 2022; DOI: `https://doi.org/10.5281/zenodo.6075092`; NTU IRB-2018-03-036)
   - Extract `repetitive-mocap-v1.0.0.zip` into `data/raw/ntu/` (analysis uses strictly `02Kinect+IMU`, comparing `unhealthy/` stroke patients vs. `pureNormal/` healthy controls [`normal` & `normalV`] across `COMB`, `RECT`, `POUR`, and `TAP` [file code `TAB`]).
3. **IRDS — IntelliRehabDS** (Corroborating Cohort 2; Miron et al., *Data* 2021; Zenodo DOI: `https://doi.org/10.5281/zenodo.4610859`, CC BY 4.0)
   - Extract `SkeletonData.zip` into `data/raw/irds/` (analysis uses strictly `Simplified/`, excluding interrupted Subject `217` and ambiguous `CorrectLabel=3`).

---

## 2. Repository Structure

```text
rehab_assessment/
├── ANALYSIS_PLAN.md                         # Version-controlled analysis plan (v1.6; lock commits 721707c, c010045, 8e330cd, 43b883b)
├── D9_DAY5_REVIEW_SUMMARY.md                # Verified Deviation D9 calibration & dose-response summary
├── configs/
│   └── skeleton_schema.py                   # Kinect v2 21/25-joint schema & anatomical graph edges
├── src/
│   ├── datasets/loaders.py                  # Real dataset loaders (TRSP, IRDS; zero synthetic generators)
│   ├── features/causal_biomechanics.py      # Strictly causal biomechanical indicators (0–30f / 0–15f baseline)
│   ├── evaluation/event_metrics.py          # Frame/event metrics, Youden's J tuning, subject-clustered Bootstrap
│   └── models/                              # Classical ML baselines (RF, GBDT, MLP) & causal ST-GCN / Dual-Stream
├── scripts/
│   ├── run_trsp_locked_study.py             # Primary TRSP zero-shot, 9-fold LOSO, leakage audit & locked_trsp_params.json
│   ├── run_d9_patient_calibration.py        # Locked Deviation D9: patient-level calibration (C0–C3), dose-response & Figs 4–5
│   ├── run_d10_same_task_calibration.py     # Locked Deviation D10: same-task single-clip calibration sensitivity
│   ├── run_ntu_external_validation.py       # Corroborating Cohort 1: NTU 02Kinect+IMU known-groups comparison
│   ├── run_irds_external_validation.py      # Corroborating Cohort 2: IRDS 15 mixed patients + Supplementary internal audit
│   ├── run_round4_analyses_and_figures.py   # Indicator-specific artifact & ±0.5 s boundary sensitivity, JSON export & Figs 2–3/S1–S4
│   ├── generate_stard_flowchart.py          # Renders Fig 1 (STARD 2015 three-cohort & D9 split flow diagram)
│   ├── generate_clinical_audit_clips.py     # Renders 24 blinded 3-view stick-figure GIFs & sealed answer key
│   ├── blinded_audit_webapp.py              # Zero-dependency local blinded rating web app (isolated Rater 1 / Rater 2)
│   └── score_clinical_audit.py              # Unblinds completed ratings, computes Cohen's kappa & artifact stratification
└── outputs/
    ├── tables/                              # All locked CSV tables (incl. d9_*.csv, d10_*.csv) + manuscript_verified_numbers.json
    ├── figures/                             # High-resolution publication figures (Figures 1–5 & S1–S4)
    └── clinical_audit/                      # 24 blinded GIFs, CLINICAL_RATER_MANUAL.md, rating sheet & answer key
```

---

## 3. Reproducing All Tables, Figures, and Verified Numbers

Verified execution environment (`outputs/tables/manuscript_verified_numbers.json`): Python `3.13.9`, PyTorch `2.15.0`, NumPy `2.1.3`, SciPy `1.15.3`, scikit-learn `1.6.1`, pandas `2.2.3`, Matplotlib `3.10.0`, protobuf `5.29.3`.

```bash
# 1. Primary TRSP zero-shot transfer, patient-only 9-fold LOSO & leakage audit
python3 scripts/run_trsp_locked_study.py

# 2. Locked Deviation D9: patient-level calibration (C0, C1-free, C1-floor, C1-unlabeled, C2, C3),
#    calibration-duration dose-response (3–15 s & full clip), frozen ST-GCN Only & Figures 4–5
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/run_d9_patient_calibration.py

# 3. Locked Deviation D10: same-task single-clip calibration sensitivity (D10-Sd2Sd & D10-Fwr)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/run_d10_same_task_calibration.py

# 4. Corroborating Cohort 1: NTU (02Kinect+IMU, 14 stroke vs. 12 healthy pureNormal)
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python3 scripts/run_ntu_external_validation.py

# 5. Corroborating Cohort 2: IRDS (15 real patients, locked zero-shot + Supplementary internal CV)
python3 scripts/run_irds_external_validation.py

# 6. Post-hoc sensitivity analyses, Holm corrections, manuscript_verified_numbers.json & Figures 2–3 / S1–S4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/run_round4_analyses_and_figures.py

# 7. Figure 1: STARD 2015 three-cohort & D9 calibration split flow diagram
python3 scripts/generate_stard_flowchart.py

# 8. Blinded clinical audit (render 24 clips -> launch isolated local web UI -> score)
python3 scripts/generate_clinical_audit_clips.py
python3 scripts/blinded_audit_webapp.py
python3 scripts/score_clinical_audit.py
```

---

## 4. Version-Controlled Locking History & Git Audit Note

All chronological lock commits are preserved in Git history (archived on GitHub and Zenodo; all-versions concept DOI `https://doi.org/10.5281/zenodo.24644340`; note that these are timestamped local Git lock commits and the plan was not registered with a third-party registry):

- **`721707c`** (`2026-11-28 22:00:10 +0800`): Locked v1.0 `ANALYSIS_PLAN.md`, causal biomechanical indicators, and healthy-tuned TRSP thresholds (Youden's *J*) before IRDS evaluation results were committed.
- **`c010045`** (`2026-11-28 22:07:22 +0800`): Locked v1.1 `ANALYSIS_PLAN.md` (Deviations D1–D5 and NTU `02Kinect+IMU` threshold-free known-groups protocol) before NTU evaluation results were committed.
- **`8e330cd`** (`2026-11-29 19:57:30 +0800`): Locked v1.5 `ANALYSIS_PLAN.md` (**Deviation D9: within-session patient-level calibration & calibration-duration dose–response**, conceived after inspecting primary zero-shot results) before the D9 calibration code and outputs were first committed (`77abcf1`, `2026-11-29 20:08:14 +0800`).
- **`43b883b`** (`2026-11-29 21:25:55 +0800`): Locked v1.6 `ANALYSIS_PLAN.md` (**Deviation D10: same-task single-clip calibration sensitivity**, append-only addition leaving D9 unchanged) before the D10 code and outputs were first committed (`90c7d5c`, `2026-11-29 21:28:31 +0800`). Verify zero post-lock edits via `git diff 43b883b HEAD -- ANALYSIS_PLAN.md` (empty output).

**Git History Transparency Note**: Zero third-party raw dataset files (`data/raw/`) or private credentials have ever been committed to Git history. Early scaffolding commits prior to the study lock (`721707c`) contained temporary unit-testing synthetic-data helper functions (`generate_synthetic_rehab_dataset`) and exploratory scripts; all synthetic utilities were subsequently deleted, and zero synthetic data were ever used in any reported table, figure, or manuscript result.

---

## 5. Funding

This work was supported by the Chongqing Joint Medical Research Project of the Science and Technology Bureau and Health Commission [grant number 2024QNXM048] (重庆市科卫联合医学科研项目，项目编号：2024QNXM048). The funder had no role in the study design, data analysis, interpretation, or writing of the manuscript.
