# Pre-Specified Statistical & Biomechanical Analysis Plan (Locked Protocol)

> **Project**: Interpretable Biomechanical Compensation Detection with Causal Individual Baseline Calibration in Post-Stroke Upper-Limb Rehabilitation  
> **Protocol Version**: v1.0 (Pre-locked prior to External Validation on IRDS Patients and NTU)  
> **Date**: 2026-11-28

---

## 1. Study Objective & Scientific Positioning

- **Primary Protagonist**: Clinically interpretable biomechanical compensation indicators (**trunk forward lean angle**, **axial trunk rotation angle**, and **shoulder elevation**) paired with **causal individual baseline calibration** using only the initial fixed segment of each movement trial.
- **Comparators**: Classical machine learning models (`RF`, `GBDT`, `MLP`) trained on the same causal biomechanical features; pure skeleton graph neural network (`ST-GCN`); and dual-stream hybrid network (`Dual-Stream Biomech-STGCN`).
- **Core Research Questions**:
  1. Can a compensation detection system trained or threshold-tuned **exclusively on scripted compensations from healthy subjects** detect **spontaneous compensations in real post-stroke patients (zero-shot cross-population transfer)**?
  2. How much does **causal individual baseline calibration** (first 30 frames = 1.0 s of each trial, zero future lookahead) improve frame-level discrimination and event-level clinical alarm performance on post-stroke patients?
  3. How severely do non-subject-disjoint splits inflate reported accuracy relative to strict subject-disjoint evaluation on real patients?

---

## 2. Verified Dataset Specifications & Exclusions

### 2.1 Primary Cohort: Toronto Rehab Stroke Pose (TRSP)
- **Source**: Deduplicated `data_new/` only (excluding identical duplicate mirror): **19 subjects** (`H01–H10` healthy controls, 115 sequences, 49,910 frames; `P01–P09` post-stroke patients, 34 sequences, 20,935 frames; 30 Hz, 25-joint Kinect v2).
- **Verified Label Encoding** (confirmed via healthy scripted condition folders):
  - `1` = No Compensation (`NoComp`)
  - `2` = Shoulder Elevation (`ShElev`)
  - `3` = Trunk Rotation (`TrRot`)
  - `4` = Trunk Forward Lean (`LnFwr`)
- **Verified Coordinate Isotropy**: Normalized isotropically by shoulder width (`||ShoulderRight - ShoulderLeft|| = 1.000`; dominant-axis relative arm length medians: X=1.007, Y=0.993, Z=1.004), confirming angular metrics in degrees are physically valid.
- **Patient Positive Distribution**: `P01`, `P06`, and `P07` have 0 compensation frames (serving as pure negative controls for false alarm rate evaluation); `P02, P03, P04, P05, P08, P09` contain spontaneous compensation frames (`ShElev`: 519 frames, `TrRot`: 1,023 frames, `LnFwr`: 290 frames; ~8.8% of total patient frames).

### 2.2 External Validation Cohort 1 (Locked One-Shot Test): IntelliRehabDS (IRDS)
- **Source**: `Simplified/` folder only (25-joint Kinect v2 3D coordinates).
- **Mandatory Exclusions** (per Miron et al., *Data* 2021 & Zenodo record `4610859`):
  - Exclude **Subject `217`** (recording interrupted mid-session; 61 samples excluded).
  - Exclude **`CorrectLabel = 3`** (12 unconfirmed samples excluded).
- **Cohort Definition**:
  - **Patients (`201–216`, excluding `217`)**: **15 patients**, **1,110 valid repetitions** (`Correct = 596`, `Incorrect = 514`).
  - **Healthy controls (`101–107`, `301–307`)**: 14 subjects, 1,406 repetitions (only 7 errors) — used **strictly for descriptive comparison**, NEVER pooled with patients when reporting main discrimination AUC/F1.
- **Posture Reporting**: Descriptive subgroup tables only (wheelchair $n=5$ patients after excluding `217`, stand-frame $n=1$ patient; no causal claims regarding posture domain shift).

### 2.3 External Validation Cohort 2 (Pending Download): NTU Stroke Kinematic Dataset
- **Source**: Jatesiktat et al., Zenodo `6075092` (14 stroke patients + healthy controls).
- **Planned Analysis** (executed once after locking TRSP parameters): Compare compensation time proportion between stroke patients and healthy controls, and evaluate Spearman correlation with Fugl-Meyer scores.

---

## 3. Pre-Specified Biomechanical Indicators & Causal Baseline Calibration

All indicators are computed strictly causally at frame $t$ (no future frames used):

1. **Trunk Forward Lean ($\theta_{\text{LnFwr}}(t)$, degrees)**:
   Sagittal inclination of trunk vector $\mathbf{v}_{\text{trunk}}(t) = \mathbf{p}_{\text{SpineShoulder}}(t) - \mathbf{p}_{\text{SpineBase}}(t)$ relative to vertical $Y$-axis, signed so forward flexion increases positively (sign verified strictly on healthy controls `H01–H10`).
2. **Axial Trunk Rotation ($\theta_{\text{TrRot}}(t)$, degrees)**:
   Horizontal-plane ($X$–$Z$) angular twist between the shoulder axis ($\mathbf{p}_{\text{ShoulderRight}} - \mathbf{p}_{\text{ShoulderLeft}}$) and pelvic/hip axis ($\mathbf{p}_{\text{HipRight}} - \mathbf{p}_{\text{HipLeft}}$).
3. **Shoulder Elevation ($h_{\text{ShElev}}(t)$, torso-scaled units)**:
   Vertical elevation of shoulders relative to `SpineShoulder` and bilateral vertical shoulder height asymmetry (`ShoulderLeft.y - ShoulderRight.y`).

### Causal Personal Baseline Calibration Rule (Locked)
- **Baseline Window**: Fixed initial **$K = 30$ frames (1.0 s at 30 Hz)** of each sequence (strictly causal; zero future lookahead; no trial-wide min/max percentiles).
- **Calibrated Indicator**:
  - $\Delta\theta_{\text{LnFwr}}(t) = \theta_{\text{LnFwr}}(t) - \text{median}_{u \in [0, K)} \theta_{\text{LnFwr}}(u)$
  - $\Delta\theta_{\text{TrRot}}(t) = \left|\theta_{\text{TrRot}}(t) - \text{median}_{u \in [0, K)} \theta_{\text{TrRot}}(u)\right|$
  - $\Delta h_{\text{ShElev}}(t) = \max\left(\Delta y_{\text{ShL}}(t), \Delta y_{\text{ShR}}(t), \left|\Delta(y_{\text{ShL}} - y_{\text{ShR}})(t)\right|\right)$ (also retaining signed left/right channels for ML comparators).
- **ML/DL Comparator Causal Buffer**: All frame-level comparator models receive strictly backward-looking causal context `[t - 14, t]` (0.5 s) so no comparator has unfair future lookahead.

---

## 4. Pre-Specified Analysis Hierarchy & Evaluation Metrics

### 4.1 Analysis Hierarchy
| Tier | Analysis | Train / Tune Set | Test Evaluation Set |
| :--- | :--- | :--- | :--- |
| **Primary Endpoint** | Zero-Shot Healthy-to-Patient Transfer (TRSP) | Healthy `H01–H10` ONLY | **Patients `P01–P09` ONLY** (all 20,935 frames & all events) |
| **Secondary Analysis 1** | Patient-Only LOSO (TRSP, 9-fold) | 8 Patients | Held-out 1 Patient (**pool all 9 folds' predictions before global metric calculation**, plus per-patient table `P01–P09`) |
| **Secondary Analysis 2** | Leakage Audit | Random frame split vs Subject-disjoint split | TRSP Patients (`P01–P09`) & IRDS Patients (`N=15`) |
| **External Validation 1** | Locked One-Shot Test (IRDS) | Locked TRSP definitions / thresholds | **IRDS Patients ONLY ($N=15$, 1,110 reps)** |
| **External Validation 2** | Locked One-Shot Test (NTU) | Locked TRSP definitions / thresholds | NTU Stroke Patients ($N=14$) vs Healthy |

### 4.2 Frame-Level & Event-Level Metrics (Strictly on Patient Data)
- **Frame-Level**: Per-class (`ShElev`, `TrRot`, `LnFwr`, `AnyComp`) ROC-AUC, PR-AUC, F1, Sensitivity, Specificity.
- **Event-Level Definitions (Locked)**:
  - **Ground-Truth Compensation Event**: Contiguous segment of identical compensation class label (`2`, `3`, or `4`) with duration $\ge \mathbf{10\text{ frames}}$ ($\approx 0.33\text{ s}$). Sensitivity analysis also reported at $\ge \mathbf{15\text{ frames}}$ ($0.50\text{ s}$).
  - **Causal Alarm Event**: Contiguous predicted positive segment lasting $\ge \mathbf{5\text{ frames}}$ ($\approx 0.17\text{ s}$, causal debounce to suppress single-frame jitter).
  - **Operating Threshold Selection**: Tuned **strictly on healthy subjects (`H01–H10`)** via subject-disjoint CV targeting balanced sensitivity/specificity (Youden's $J$ on healthy) — NEVER tuned on patient outcomes.
  - **Event Detection Rate (Event Recall)**: Proportion of ground-truth compensation events overlapped by $\ge 1$ alarm frame.
  - **False Alarms per Minute (FA/min)**: Number of distinct alarm episodes occurring entirely within `NoComp` frames divided by total `NoComp` duration in minutes.
  - **Detection Latency (s)**: Median time from true event onset to first overlapping alarm frame among detected events.
- **Statistical Inference**:
  - **Subject-Clustered Bootstrap 95% CI** ($B = 1,000$ resamples of **subjects** with replacement; never frame-level bootstrap).
  - **Per-Patient Reporting**: Every main table is accompanied by individual results for all 9 TRSP patients (`P01–P09`) and all 15 IRDS patients.
  - **Removed Analyses**: Decision Curve Analysis (DCA), posture fairness/domain-shift causal claims, unverified ECE targets, and "Home-Based" title phrasing are explicitly excluded.

---

## 5. Pre-Registration Locking Policy

1. Complete all TRSP primary, LOSO, and leakage analyses and freeze all indicator formulas, baseline duration ($K=30$), event definitions ($\ge 10$ frames, debounce $\ge 5$ frames), operating thresholds, and model hyperparameters.
2. Commit `ANALYSIS_PLAN.md` and locked source code to Git and record the exact commit SHA.
3. Run External Validation 1 (IRDS 15 patients) and External Validation 2 (NTU) **strictly once** using the locked commit without backward tuning.
