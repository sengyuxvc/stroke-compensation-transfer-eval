# Pre-Specified Statistical & Biomechanical Analysis Plan (v1.2 – Round-3 Audit, Sensitivity & Clinical Verification Update)

> **Working Title**: *Simulated compensation does not transfer to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation of skeleton-based compensation detection*  
> **Original Lock Commit (Pre-IRDS)**: `721707c32861413b937cb464a0d5de683172283c` (`721707c`)  
> **v1.1 Lock Commit (Pre-NTU)**: `c010045865730b219350b512fa1a6e601e84d663` (`c010045`)  
> **v1.2 Update Date**: 2026-11-28 (Adds post-hoc sensitivity analyses, Holm multiplicity control, unit standardization, and pre-specified Post-Hoc Blinded Clinical Audit protocol prior to therapist rating)

---

## 1. Study Framing & Core Research Questions

This is a leakage-controlled, multi-cohort **diagnostic/evaluation study** (reported per **STARD 2015** and relevant **TRIPOD+AI** items) examining whether compensation detectors developed or threshold-tuned on healthy volunteers' scripted demonstrations generalize to spontaneous compensations in post-stroke patients.

1. **Primary Endpoint (TRSP Zero-Shot Transfer)**: Do interpretable biomechanical indicators (uncalibrated or with causal initial-segment baseline calibration) and comparator ML/DL models (`RF`, `GBDT`, `MLP`, `ST-GCN`, `Dual-Stream`), trained/tuned strictly on healthy controls (`H01–H10`), achieve clinically acceptable frame- and event-level detection on real post-stroke patients (`P01–P09`)?
2. **Secondary Analysis 1 (TRSP Patient-Only 9-Fold LOSO)**: What is subject-disjoint performance when supervised models are trained solely on patients (`P01–P09`), reported as both **pooled** and **median per-patient** AUC plus individual patient breakdowns?
3. **Secondary Analysis 2 (Leakage Audit)**: How much do non-subject-disjoint splits inflate performance on real patients (TRSP 9 patients; IRDS 15 patients in Supplementary)?
4. **External Validation 1 (IRDS 15 Patients, Locked Commit `721707c`)**: Do locked TRSP biomechanical indicators distinguish patient-level correct vs. incorrect rehabilitation movements without retuning?
5. **External Validation 2 (NTU Zenodo `6075092`, Locked Commit `c010045`)**: Do threshold-free causal-baseline-calibrated kinematic excursions (`02Kinect+IMU`) differ between chronic stroke survivors ($n=14$) and healthy controls (`pureNormal`, $n=12$)?

---

## 2. Pre-Specified Indicator Definitions, Units & Metric Rules

All clinical metrics are computed **strictly on patient data** (TRSP `P01–P09`; IRDS 15 patients excluding `217`). Zero synthetic data or synthetic outputs are permitted anywhere in `outputs/figures/`, `outputs/tables/`, or manuscript results.

### 2.1 Unified Biomechanical Indicator Definitions & Units
Let $p_j(t) = (x_j(t), y_j(t), z_j(t))$ denote 3D Kinect v2 joint positions ($X$: left-to-right, $Y$: vertical upward, $Z$: depth away from camera) and let $B = \{0, 1, \dots, K-1\}$ denote the strictly causal initial baseline segment ($K = 30$ frames = $1.0\text{ s}$ at 30 Hz on TRSP/NTU; $K = 15$ frames = $0.5\text{ s}$ on short IRDS trials, Deviation D1). Define the causal baseline torso length:
$$L_{\text{torso}} = \operatorname{median}_{t \in B} \bigl\| p_{\text{SpineShoulder}}(t) - p_{\text{SpineBase}}(t) \bigr\|_2.$$

1. **Shoulder Elevation (`ShElev`, unit: `torso-normalized units`)**:
   $$s_{\text{ShL}}(t) = \frac{y_{\text{ShoulderLeft}}(t) - y_{\text{SpineShoulder}}(t)}{L_{\text{torso}}}, \quad s_{\text{ShR}}(t) = \frac{y_{\text{ShoulderRight}}(t) - y_{\text{SpineShoulder}}(t)}{L_{\text{torso}}}$$
   $$\text{ShElev}_{\text{raw}}(t) = \max\bigl(s_{\text{ShL}}(t),\, s_{\text{ShR}}(t)\bigr), \quad \text{ShElev}_{\text{cal}}(t) = \max\Bigl(s_{\text{ShL}}(t) - \operatorname{median}_{u \in B} s_{\text{ShL}}(u),\; s_{\text{ShR}}(t) - \operatorname{median}_{u \in B} s_{\text{ShR}}(u)\Bigr).$$
   *(Unit standardization: uniformly termed **`torso-normalized units`** throughout all tables, figures, and manuscript prose.)*
2. **Axial Trunk Rotation (`TrRot`, unit: `degrees`)**:
   $$\theta_{\text{yaw}}(t) = \operatorname{atan2}\bigl(z_{\text{ShoulderRight}}(t) - z_{\text{ShoulderLeft}}(t),\; x_{\text{ShoulderRight}}(t) - x_{\text{ShoulderLeft}}(t)\bigr) \times \frac{180}{\pi}$$
   $$\text{TrRot}_{\text{raw}}(t) = |\theta_{\text{yaw}}(t)|, \quad \text{TrRot}_{\text{cal}}(t) = \bigl|\operatorname{wrap}_{[-180,180]}\bigl(\theta_{\text{yaw}}(t) - \operatorname{median}_{u \in B} \theta_{\text{yaw}}(u)\bigr)\bigr|.$$
3. **Trunk Forward Lean (`LnFwr`, unit: `degrees`)**:
   $$\phi_{\text{fwd}}(t) = \operatorname{atan2}\Bigl(-(z_{\text{SpineShoulder}}(t) - z_{\text{SpineBase}}(t)),\; \max\bigl(y_{\text{SpineShoulder}}(t) - y_{\text{SpineBase}}(t),\, 10^{-4}\bigr)\Bigr) \times \frac{180}{\pi}$$
   $$\text{LnFwr}_{\text{raw}}(t) = \phi_{\text{fwd}}(t), \quad \text{LnFwr}_{\text{cal}}(t) = \phi_{\text{fwd}}(t) - \operatorname{median}_{u \in B} \phi_{\text{fwd}}(u).$$

### 2.2 Evaluation Metrics & Multiplicity / Sample-Size Discipline
- **Frame-level**: ROC-AUC, PR-AUC, F1, Sensitivity, Specificity.
- **Event-level** (pre-specified `min_event_frames = 10` [0.33 s at 30 Hz], sensitivity `15` [0.50 s]; strictly causal alarm debounce `min_alarm_frames = 5` [0.17 s]):
  - **Event Detection Rate**: Proportion of ground-truth compensation events overlapped by $\ge 1$ alarm frame.
  - **Pre-Active Event Proportion (`PreActive_pct`)**: Proportion of detected events where the alarm was **already active at event onset** (`alarm[ev_s] == True`).
  - **Post-Onset Detection Latency (s)**: Median time from event onset to first alarm computed **strictly over newly triggered alarms** (`alarm[ev_s] == False` and alarm activates during `[ev_s + 1, ev_e)`).
  - **False Alarms per Minute (`FA/min`)**: Distinct alarm episodes occurring entirely within `NoComp` frames divided by total `NoComp` minutes.
  - **NoComp Alarm Time Proportion (`NoComp_Alarm_Time_pct`)**: Percentage of all `NoComp` frames during which the alarm is active (`100 × mean(alarm[NoComp])`).
  - **Trivial Reference Baselines**: `Always-Alarm` and `Never-Alarm` reported alongside all methods.
- **Inference, Sample-Size & Multiplicity Control**:
  - Every row reports **effective positive patients / total events** (`ShElev`: 3 patients / 24 events; `TrRot`: 5 patients / 38 events; `LnFwr`: **2 patients** / 11 events).
  - `LnFwr` (`n=2` positive patients: `P05, P08`) is reported **descriptively per patient without Bootstrap CI**; `ShElev` (`n=3` positive patients: `P02, P03, P08`) Bootstrap CIs are explicitly flagged as **exploratory**.
  - On IRDS, **sample-level $p$-values are excluded**; inference uses strictly **subject-clustered Bootstrap 95% CI ($B=1,000$)** and **patient-level paired Wilcoxon signed-rank test ($n=15$)**, with **Holm–Bonferroni step-down adjustment** across the 8 primary locked tests (`Holm_p_Primary8`) and all 12 tests including exploratory (`Holm_p_All12`).
  - On NTU, the 3 pre-specified primary indicators (`LnFwr_abs_p95_deg`, `TrRot_abs_p95_deg`, `ShElev_abs_p95_deg`) are evaluated at the **subject level ($N=26$)** via exact two-sided Mann–Whitney $U$ test with **Holm–Bonferroni step-down adjustment** (`Holm_p_3Primary`) and Cliff's $\delta$ (subject-level Bootstrap 95% CI, $B=2,000$).

---

## 3. Pre-Specified Protocol for External Validation 2: NTU Dataset (`Zenodo 6075092`, Locked Prior to Execution in `c010045`)

- **System Selection**: Strictly **`02Kinect+IMU`** (30.0 Hz from `kTime` ms; verified only system with non-zero `trunkFrontalTilt`, `trunkOrientationY`, and `preShoulderUp`).
- **Groups**: 14 chronic right-arm-affected stroke survivors (`unhealthy/`) vs. 12 healthy controls (`pureNormal/` only; strictly excluding `mixAbnormal/`).
- **Tasks**: All 4 standardized repetitive upper-limb tasks (`comb`, `pour`, `rect`, `tab`; 228 sessions).
- **Causal Personal Baseline**: Fixed initial **30 frames = 1.0 s**.
- **Pre-Specified 3 Primary Threshold-Free Indicators** (subject median across trials of per-trial 95th-percentile excursion):
  1. **Trunk Forward Lean**: `p95(|trunkFrontalTilt(t) - median(trunkFrontalTilt[0:30])|)` (degrees).
  2. **Axial Trunk Rotation**: `p95(|trunkOrientationY(t) - median(trunkOrientationY[0:30])|)` (degrees).
  3. **Affected Shoulder Elevation**: `p95(|rightSide.preShoulderUp(t) - median(rightSide.preShoulderUp[0:30])|)` (degrees).
  - *Planned secondary check*: signed positive shoulder elevation `p95(rightSide.preShoulderUp(t) - median(...))`.
- **FMA Correlation**: Deferred — verified `FeatureExport_pb2.py` contains no per-subject FMA score field.

---

## 4. Post-Hoc / Exploratory Analyses & Sensitivity Analyses (Explicitly Separated from Primary Endpoints)

All analyses below were specified after inspecting initial TRSP results and are strictly labeled **post hoc / exploratory** (primary endpoints and locked thresholds remain unchanged):

1. **Amplitude Distribution Comparison**: Relative-to-baseline excursions comparing (a) Healthy Scripted Compensation frames ($n=10$), (b) Stroke Patient Spontaneous Compensation frames ($n=2\text{–}5$), and (c) Stroke Patient `NoComp` frames ($n=9$), reporting **median differences** (never unstable fold multiples) and overlaying **per-subject medians**.
2. **Threshold–Alarm-Time Tradeoff Curves**: Sweeping operating thresholds descriptively to map Event Detection Rate vs. `NoComp_Alarm_Time_pct` (never used to retune thresholds).
3. **Post-Hoc Sensitivity 1 — Tracking Artifact Audit & Removal**:
   - **Pre-defined kinematic artifact rules** (applied identically to all 20,935 patient frames): a frame is flagged as a Kinect tracking artifact if either (i) any proximal trunk/shoulder joint (`SpineBase, SpineMid, SpineShoulder, ShoulderLeft, ShoulderRight`) exhibits a single-frame Euclidean jump `> 0.15` shoulder-width units (padded `±2` frames), OR (ii) `|ShElev_cal(t)| > 0.25` torso-normalized units (anatomically implausible sustained shoulder elevation lock).
   - Quantify `% artifact frames`, `% of NoComp alarm frames inside artifact zones`, and recompute causal primary metrics after excluding artifact frames.
4. **Post-Hoc Sensitivity 2 — Scapula-Free Trunk Reference**:
   - Because shoulder-line yaw (`ShoulderRight - ShoulderLeft`) can conflate **scapular protraction** with axial thoracic rotation during seated reaching (while seated Kinect hip joints suffer frequent occlusion/instability), evaluate an alternative scapula-free midline spine indicator (`SpineBase → SpineShoulder` coronal-plane lateral angular deviation relative to 30-frame baseline, excluding both shoulder joints) using the exact same healthy-only threshold tuning and patient evaluation pipeline.
5. **Post-Hoc Blinded Clinical Audit of False-Alarm & True-Positive Clips (Pre-Specified Prior to Rating)**:
   - **Clinical Rationale**: Three TRSP patients (`P01, P06, P07`) have zero ground-truth compensation frames yet trigger frequent alarms. To distinguish genuine detector false alarms from **potentially unlabeled spontaneous compensations** in the original dataset annotations, two rehabilitation therapists will perform a blinded visual audit of 3D stick-figure animations (TRSP provides no raw RGB video).
   - **Sampling Rules**:
     - Sample **24 clips** total from `P01–P09`: **12 longest `NoComp` false-alarm episodes** (4 per class across `ShElev`, `TrRot`, `LnFwr`; minimum duration $\ge 10$ frames; capped at $\le 2$ false alarms per patient per class for diversity) plus **12 ground-truth true-positive compensation episodes** (4 per class as positive controls).
     - Each clip includes $\pm 15$ frames ($0.5\text{ s}$) of pre/post movement context, capped at 120 frames ($4.0\text{ s}$) centered on the episode, rendered as synchronized **3-view stick-figure animations** (Front $X\text{–}Y$, Side $Z\text{–}Y$, Top $X\text{–}Z$; 15 fps; root-centered on frame-0 `SpineBase`).
     - Presentation order is randomly shuffled (fixed seed `2026`); clip filenames (`CLIP_001.gif`–`CLIP_024.gif`) and headers display **zero ground-truth labels, zero subject IDs, and zero alarm indicators**.
   - **Blinded Rating Criteria**: Two independent rehabilitation therapists (`Rater 1`, `Rater 2`), blinded to both dataset labels and algorithm alarms, independently score each clip in `outputs/clinical_audit/blinded_rating_sheet.csv` for:
     1. Presence of clinically noticeable proximal compensation (`0 = No`, `1 = Yes`);
     2. Primary compensation type (`NoComp`, `ShElev`, `TrRot`, `LnFwr`).
   - **Statistical Analysis (`scripts/score_clinical_audit.py`)**: Unseal `SEALED_ANSWER_KEY.csv` **only after both raters lock their sheets**. Compute inter-rater agreement (**Cohen's $\kappa$** for binary presence and 4-class type), clinician-confirmed compensation rate among **labeled True Positives** (validity check of stick-figure readability), and clinician-confirmed **consensus compensation rate among algorithmic False Alarms** (estimating the plausible upper bound of label-omission contribution to apparent false-alarm rates).

---

## 5. Protocol Deviations Log (Transparent Audit Trail)

| ID | Date | Deviation from Prior Locked Version | Reason & Handling |
| :--- | :--- | :--- | :--- |
| **D1** | 2026-11-28 | IRDS baseline window set to **15 frames (0.5 s)** vs. TRSP **30 frames (1.0 s)** | IRDS contains short single repetitions (~50–60 frames total); 30 frames would consume >50% of the movement. Documented explicitly as a protocol deviation. |
| **D2** | 2026-11-28 | `TrLat_p95` and `ShAsym_p95` evaluated alongside locked 3 indicators on IRDS | TRSP has no lateral-lean ground-truth class; these two indicators are labeled **exploratory** on IRDS. |
| **D3** | 2026-11-28 | IRDS internal 15-patient LOSO / GroupKFold model comparison moved from External Validation 1 to **Supplementary Material** | Re-training classifiers on IRDS is internal cross-validation rather than external validation; External Validation 1 retains only locked zero-shot indicators. |
| **D4** | 2026-11-28 | NTU FMA correlation deferred; NTU switched to threshold-free known-groups comparison on `02Kinect+IMU` | Verified `FeatureExport_pb2.py` lacks FMA scores; NTU shoulder elevation is in degrees (Kinect+IMU fusion) rather than TRSP torso-normalized units. Locked in `c010045` prior to NTU execution. |
| **D5** | 2026-11-28 | Added `PreActive_pct`, post-onset-only latency, `NoComp_Alarm_Time_pct`, `Always/Never-Alarm` baselines, median per-patient LOSO AUC; removed sample-level IRDS MWU $p$-values | Eliminates continuous-alarm latency/FA artifacts, clarifies LOSO pooling/sign effects, and enforces subject-level statistical independence. |
| **D6** | 2026-11-28 | Added Holm–Bonferroni multiplicity adjustment (NTU 3 primary; IRDS 8 primary / 12 total), post-hoc tracking-artifact and scapula-free trunk reference sensitivity analyses, and post-hoc blinded 2-therapist clinical audit | Implemented per Round-3 methodological & clinical review without altering any locked primary endpoints or thresholds; all legacy/synthetic artifacts purged from codebase and outputs. |
