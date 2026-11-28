# Pre-Specified Statistical & Biomechanical Analysis Plan (v1.1 – Updated Prior to NTU Execution)

> **Working Title**: *Simulated compensation does not transfer to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation of skeleton-based compensation detection*  
> **Original Lock Commit (Pre-IRDS)**: `721707c32861413b937cb464a0d5de683172283c`  
> **v1.1 Update Date**: 2026-11-28 (Committed to Git strictly PRIOR to executing NTU External Validation 2)

---

## 1. Study Framing & Core Research Questions

This is a leakage-controlled, multi-cohort **evaluation study** examining whether compensation detectors developed or threshold-tuned on healthy volunteers' scripted demonstrations generalize to spontaneous compensations in post-stroke patients.

1. **Primary Endpoint (TRSP Zero-Shot Transfer)**: Do interpretable biomechanical indicators (uncalibrated or with causal initial-segment baseline calibration) and comparator ML/DL models (`RF`, `GBDT`, `MLP`, `ST-GCN`, `Dual-Stream`), trained/tuned strictly on healthy controls (`H01–H10`), achieve clinically acceptable frame- and event-level detection on real post-stroke patients (`P01–P09`)?
2. **Secondary Analysis 1 (TRSP Patient-Only 9-Fold LOSO)**: What is subject-disjoint performance when supervised models are trained solely on patients (`P01–P09`), reported as both **pooled** and **median per-patient** AUC plus individual patient breakdowns?
3. **Secondary Analysis 2 (Leakage Audit)**: How much do non-subject-disjoint splits inflate performance on real patients (TRSP 9 patients; IRDS 15 patients in Supplementary)?
4. **External Validation 1 (IRDS 15 Patients, Locked Commit `721707c`)**: Do locked TRSP biomechanical indicators distinguish patient-level correct vs. incorrect rehabilitation movements without retuning?
5. **External Validation 2 (NTU Zenodo `6075092`, Locked in v1.1 Below)**: Do threshold-free causal-baseline-calibrated kinematic excursions (`02Kinect+IMU`) differ between chronic stroke survivors ($n=14$) and healthy controls (`pureNormal`, $n=12$)?

---

## 2. Pre-Specified Metric Definitions (Refined in v1.1)

All clinical metrics are computed **strictly on patient data** (TRSP `P01–P09`; IRDS 15 patients excluding `217`).

- **Frame-level**: ROC-AUC, PR-AUC, F1, Sensitivity, Specificity.
- **Event-level** (pre-specified `min_event_frames = 10` [0.33 s at 30 Hz], sensitivity `15` [0.50 s]; strictly causal alarm debounce `min_alarm_frames = 5` [0.17 s]):
  - **Event Detection Rate**: Proportion of ground-truth compensation events overlapped by $\ge 1$ alarm frame.
  - **Pre-Active Event Proportion (`PreActive_pct`)**: Proportion of detected events where the alarm was **already active at event onset** (`alarm[ev_s] == True`).
  - **Post-Onset Detection Latency (s)**: Median time from event onset to first alarm computed **strictly over newly triggered alarms** (`alarm[ev_s] == False` and alarm activates during `[ev_s + 1, ev_e)`). Pre-active events are excluded from latency so continuous alarms cannot artificially yield `0.00 s` latency.
  - **False Alarms per Minute (`FA/min`)**: Distinct alarm episodes occurring entirely within `NoComp` frames divided by total `NoComp` minutes.
  - **NoComp Alarm Time Proportion (`NoComp_Alarm_Time_pct`)**: Percentage of all `NoComp` frames during which the alarm is active (`100 × mean(alarm[NoComp])`), preventing continuous-alarm policies from appearing low-FA.
  - **Trivial Reference Baselines**: `Always-Alarm` and `Never-Alarm` reported alongside all methods.
- **Inference & Sample-Size Discipline**:
  - Every row reports **effective positive patients / total events** (`ShElev`: 3 patients / 24 events; `TrRot`: 5 patients / 38 events; `LnFwr`: **2 patients** / 11 events).
  - Because `LnFwr` has only **2 positive patients (`P05`, `P08`)**, `LnFwr` is reported **descriptively per patient without Bootstrap CI** or inferential claims.
  - Because `ShElev` has only **3 positive patients (`P02`, `P03`, `P08`)**, Bootstrap CIs are explicitly flagged as **exploratory**.
  - On IRDS, **sample-level $p$-values are excluded** (non-independent repeated trials per patient); inference uses strictly **subject-clustered Bootstrap 95% CI ($B=1,000$)** and **patient-level paired Wilcoxon test** ($n=15$ independent patients).

---

## 3. Pre-Specified Protocol for External Validation 2: NTU Dataset (`Zenodo 6075092`, Locked Prior to Execution)

- **System Selection**: Strictly **`02Kinect+IMU`** (verified on healthy `pureNormal` that `01KinectAlone` and `03Marker-based` contain zero-valued `trunkFrontalTilt` channels).
- **Groups**:
  - **Stroke Patients**: All 14 stroke survivors in `unhealthy/` (`CMT, CST, JSH, KKT, LKL, LSL, NAH, NAV, NHC, NRH, QSL, SGH, STV, TKB`; all right-arm affected).
  - **Healthy Controls**: All 12 healthy subjects in **`pureNormal/` ONLY** (`AL, AR, ED, JK, JX, JY, LP, MJ, NT, PG, SS, YC`; strictly excluding `mixAbnormal/`).
- **Tasks**: All 4 standardized repetitive upper-limb tasks (`comb`, `pour`, `rect`, `tab`).
- **Causal Personal Baseline**: Fixed initial **30 frames = 1.0 s** (verified `02Kinect+IMU` sampling rate = 30.0 Hz from `kTime` ms timestamps).
- **Locked Threshold-Free Indicator Mapping** (avoiding unit/algorithm mismatch with TRSP thresholds):
  - **Trunk Forward Lean**: `trunkFrontalTilt` (degrees) → per-trial 95th percentile of `|x(t) - median(x[0:30])|`.
  - **Axial Trunk Rotation**: `trunkOrientationY` (degrees) → per-trial 95th percentile of `|x(t) - median(x[0:30])|`.
  - **Shoulder Elevation (affected right arm)**: `rightSide.preShoulderUp` (degrees) → per-trial 95th percentile of `|x(t) - median(x[0:30])|` (and signed positive lift `p95(x(t) - median(x[0:30]))` as planned secondary check).
- **Subject-Level Aggregation & Statistical Summary**:
  - Compute per-subject median across all trials (overall across 4 tasks, plus per-task breakdown).
  - Compare 14 stroke patients vs. 12 healthy controls via **Cliff's delta ($\delta$)** with **Subject-Clustered Bootstrap 95% CI ($B=2,000$)** and exact two-sided Mann–Whitney $U$ test at the **subject level ($N=26$ independent subjects)**, plus complete per-subject listing of all 26 participants.
- **FMA Correlation**: Deferred — verified that `FeatureExport_pb2.py` contains only `subjectName`, `recordName`, and frame-level kinematics with **no per-subject FMA score field** (README reports only cohort range 19–41/42).

---

## 4. Post-Hoc / Exploratory Analyses (Explicitly Separated from Primary Endpoints)

The following analyses were added after inspecting Round-1 TRSP results and are explicitly labeled **post hoc / exploratory**:
1. **Amplitude Distribution Comparison**: Relative-to-baseline excursion distributions (in degrees or shoulder-width units) comparing (a) Healthy Scripted Compensation frames, (b) Stroke Patient Spontaneous Compensation frames, and (c) Stroke Patient NoComp frames, with healthy-tuned thresholds overlaid.
2. **Threshold–Alarm-Time Tradeoff Curves**: Sweeping operating thresholds across `ShElev`, `TrRot`, and `LnFwr` to map Event Detection Rate against `NoComp_Alarm_Time_pct` (strictly descriptive; NOT used to retune thresholds).

---

## 5. Protocol Deviations Log (Transparent Audit Trail)

| ID | Date | Deviation from v1.0 (`721707c`) | Reason & Handling |
| :--- | :--- | :--- | :--- |
| **D1** | 2026-11-28 | IRDS baseline window set to **15 frames (0.5 s)** vs. TRSP **30 frames (1.0 s)** | IRDS contains short single repetitions (~50–60 frames total); 30 frames would consume >50% of the movement. Documented explicitly as a protocol deviation. |
| **D2** | 2026-11-28 | `TrLat_p95` and `ShAsym_p95` evaluated alongside locked 3 indicators on IRDS | TRSP has no lateral-lean ground-truth class; these two indicators are labeled **exploratory** on IRDS. |
| **D3** | 2026-11-28 | IRDS internal 15-patient LOSO / GroupKFold model comparison moved from External Validation 1 to **Supplementary Material** | Re-training classifiers on IRDS is internal cross-validation rather than external validation (and overlaps with Zhu et al., *Front Med* 2026); External Validation 1 retains only locked zero-shot indicators. |
| **D4** | 2026-11-28 | NTU FMA correlation deferred; NTU switched to threshold-free known-groups comparison on `02Kinect+IMU` | Verified `FeatureExport_pb2.py` lacks FMA scores; NTU shoulder elevation is in degrees (Kinect+IMU fusion) rather than TRSP normalized distance units, making direct TRSP threshold transfer physically invalid. Locked in v1.1 prior to running NTU. |
| **D5** | 2026-11-28 | Added `PreActive_pct`, post-onset-only latency, `NoComp_Alarm_Time_pct`, `Always/Never-Alarm` baselines, median per-patient LOSO AUC; removed sample-level IRDS MWU $p$-values | Implemented per Round-2 methodological review to eliminate continuous-alarm latency/FA artifacts, clarify LOSO pooling/sign effects, and ensure subject-level statistical independence. |
