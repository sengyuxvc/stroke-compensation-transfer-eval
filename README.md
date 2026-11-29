# Leakage-Controlled Multi-Cohort Evaluation of Post-Stroke Compensation Detection

This repository contains the complete analysis code, version-controlled statistical analysis plan, locked biomechanical indicator definitions, blinded clinical audit tools, and manuscript drafts for:

> **Detectors tuned on simulated compensation transfer poorly to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation**

Zero synthetic data are generated or used anywhere in this study; all results are computed exclusively from three publicly available, de-identified clinical rehabilitation datasets (**TRSP**, **IntelliRehabDS [IRDS]**, and **NTU Repetitive Motion Capture**).

---

## 1. Public Datasets & Download Instructions

Place the extracted public datasets under `data/raw/` (raw data are not redistributed in this repository; please download directly from the original authors):

1. **TRSP — Toronto Rehab Stroke Pose Dataset** (Dolatabadi et al., *PervasiveHealth* 2017, doi:`10.1145/3154862.3154925`; Zhi et al., *IEEE JTEHM* 2018, doi:`10.1109/JTEHM.2017.2780836`)
   - Extract the unique `data_new/` directory (excluding the byte-identical duplicate `robot/data_new/` directory) into `data/raw/trsp/` (`H01–H10`, `P01–P09`).
2. **IRDS — IntelliRehabDS** (Miron et al., *Data* 2021; Zenodo DOI: `https://doi.org/10.5281/zenodo.4610859`)
   - Extract `SkeletonData.zip` into `data/raw/irds/` (analysis uses strictly `Simplified/`, excluding interrupted Subject `217` and ambiguous `CorrectLabel=3`).
3. **NTU — Extracted Kinematic Features from Repetitive Upper-Limb Movements** (Jatesiktat et al., Zenodo v1.0.0, 2022; DOI: `https://doi.org/10.5281/zenodo.6075092`; NTU IRB-2018-03-036)
   - Extract `repetitive-mocap-v1.0.0.zip` into `data/raw/ntu/` (analysis uses strictly `02Kinect+IMU`, comparing `unhealthy/` stroke patients vs. `pureNormal/` healthy controls across `COMB`, `RECT`, `POUR`, and `TAP` [file code `TAB`]).

---

## 2. Repository Structure

```text
rehab_assessment/
├── ANALYSIS_PLAN.md                         # Version-controlled analysis plan & deviations D1–D7
├── CURRENT_RESULTS_SUMMARY.md               # Synchronized numerical results summary
├── MANUSCRIPT_FULL_DRAFT.md                 # Complete JNER-ready English manuscript draft (STARD 2015 + TRIPOD+AI)
├── RESEARCH_PROGRESS_AND_ROADMAP.md         # Current status & pre-submission checklist
├── ZENODO_UPLOAD_GUIDE.md                   # Ready-to-paste Zenodo metadata & archiving checklist
├── configs/
│   └── skeleton_schema.py                   # Kinect v2 21/25-joint schema & anatomical graph edges
├── src/
│   ├── datasets/loaders.py                  # Real dataset loaders (TRSP, IRDS; zero synthetic generators)
│   ├── features/causal_biomechanics.py      # Strictly causal biomechanical indicators (0–30f / 0–15f baseline)
│   ├── evaluation/event_metrics.py          # Frame/event metrics, Youden's J tuning, subject-clustered Bootstrap
│   └── models/                              # Classical ML baselines (RF, GBDT, MLP) & causal ST-GCN / Dual-Stream
├── scripts/
│   ├── run_trsp_locked_study.py             # Primary TRSP zero-shot, 9-fold LOSO, leakage audit & locked_trsp_params.json
│   ├── run_irds_external_validation.py      # External Validation 1 (IRDS 15 patients) + Supplementary internal audit
│   ├── run_ntu_external_validation.py       # External Validation 2 (NTU 02Kinect+IMU known-groups comparison)
│   ├── run_round4_analyses_and_figures.py   # Indicator-specific artifact & ±0.5 s boundary sensitivity, JSON export & Figs 2–6/S1
│   ├── generate_stard_flowchart.py          # Renders Fig 1 (STARD 2015 participant & data flow diagram)
│   ├── generate_clinical_audit_clips.py     # Renders 24 blinded 3-view stick-figure GIFs & sealed answer key
│   ├── blinded_audit_webapp.py              # Zero-dependency local blinded rating web app (isolated Rater 1 / Rater 2)
│   └── score_clinical_audit.py              # Unblinds completed ratings, computes Cohen's kappa & artifact stratification
└── outputs/
    ├── tables/                              # All locked CSV tables + manuscript_verified_numbers.json
    ├── figures/                             # Publication figures: Figure1–Figure6 + FigureS1
    └── clinical_audit/                      # 24 blinded GIFs, CLINICAL_RATER_MANUAL.md, rating sheet & answer key
```

---

## 3. Reproducing All Tables, Figures, and Verified Numbers

Verified execution environment (`outputs/tables/manuscript_verified_numbers.json`): Python `3.13.9`, PyTorch `2.15.0`, NumPy `2.1.3`, SciPy `1.15.3`, scikit-learn `1.6.1`, pandas `2.2.3`, Matplotlib `3.10.0`, protobuf `5.29.3`.

```bash
# 1. Primary TRSP zero-shot transfer, patient-only 9-fold LOSO & leakage audit
python3 scripts/run_trsp_locked_study.py

# 2. External Validation 1: IRDS (15 real patients, locked zero-shot + Supplementary internal CV)
python3 scripts/run_irds_external_validation.py

# 3. External Validation 2: NTU (02Kinect+IMU, 14 stroke vs. 12 healthy pureNormal)
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python3 scripts/run_ntu_external_validation.py

# 4. Post-hoc sensitivity analyses, Holm corrections, manuscript_verified_numbers.json & Figures 2–6 + S1
python3 scripts/run_round4_analyses_and_figures.py

# 5. Figure 1: STARD 2015 three-cohort participant and data flow diagram
python3 scripts/generate_stard_flowchart.py

# 6. Blinded clinical audit (render 24 clips -> launch isolated local web UI -> score)
python3 scripts/generate_clinical_audit_clips.py
python3 scripts/blinded_audit_webapp.py
python3 scripts/score_clinical_audit.py
```

---

## 4. Version-Controlled Locking History & Git Audit Note

All chronological lock commits are preserved in Git history (and archived via GitHub + Zenodo DOI + OSF; all initial locks and iterative methodological reviews occurred on 2026-11-28, with clinical audit rater documentation finalized on 2026-11-29):

- **`721707c`**: Locked v1.0 `ANALYSIS_PLAN.md`, causal biomechanical indicators, and healthy-tuned TRSP thresholds (Youden's $J$) prior to running External Validation 1 (IRDS).
- **`c010045`**: Locked v1.1 `ANALYSIS_PLAN.md` (Deviations D1–D5 and NTU `02Kinect+IMU` threshold-free known-groups protocol) prior to running External Validation 2 (NTU).

**Git History Transparency Note**: Zero third-party raw dataset files (`data/raw/`) or private credentials have ever been committed to Git history. Early scaffolding commits prior to the study lock (`721707c`) contained temporary unit-testing synthetic-data helper functions (`generate_synthetic_rehab_dataset`) and exploratory scripts; all synthetic utilities were subsequently deleted, and zero synthetic data were ever used in any reported table, figure, or manuscript result.

---

## 5. Funding

This work was supported by the Chongqing Joint Medical Research Project of the Science and Technology Bureau and Health Commission [grant number 2024QNXM048] (重庆市科卫联合医学科研项目，项目编号：2024QNXM048).
