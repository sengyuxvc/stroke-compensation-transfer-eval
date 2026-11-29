# Version-Controlled Statistical & Biomechanical Analysis Plan (v1.4 – Final Submission Sync)

> **Working Title**: *Detectors tuned on simulated compensation transfer poorly to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation*  
> **Version-Controlled Lock Commits** *(note: local Git commits document chronological analysis locking and will be mirrored to GitHub + archived on Zenodo for third-party DOI timestamping and uploaded to OSF; not claimed as formal third-party pre-registration)*:
> - `721707c32861413b937cb464a0d5de683172283c` (`721707c`): v1.0 locked prior to IRDS External Validation 1  
> - `c010045865730b219350b512fa1a6e601e84d663` (`c010045`): v1.1 locked prior to NTU External Validation 2  
> **v1.4 Update Date**: 2026-11-29 (Updates Section 4.6 to document actual blinded rating by two co-author rehabilitation physicians [C.L., J.C.] with blinding/custody handled exclusively by Y.S.; removes unused pre-rating calibration wording; logs Deviation D8)

---

## 1. Study Framing & Core Research Questions

This is a leakage-controlled, multi-cohort **diagnostic/evaluation study** (reported per **STARD 2015** and relevant **TRIPOD+AI** items) examining whether compensation detectors developed or threshold-tuned on healthy volunteers' scripted demonstrations transfer to spontaneous compensations in post-stroke patients.

1. **Primary Endpoint (TRSP Zero-Shot Transfer)**: Do interpretable biomechanical indicators (uncalibrated or with causal initial-segment baseline calibration) and comparator ML/DL models (`RF`, `GBDT`, `MLP`, `ST-GCN`, `Dual-Stream`), trained/tuned strictly on healthy controls (`H01–H10`), achieve clinically usable frame- and event-level detection on real post-stroke patients (`P01–P09`)?
2. **Secondary Analysis 1 (TRSP Patient-Only 9-Fold LOSO)**: Subject-disjoint supervised performance on patients (`P01–P09`), reported as pooled and median per-patient AUC plus per-patient breakdowns.
3. **Secondary Analysis 2 (Leakage Audit)**: Inflation caused by non-subject-disjoint splits on TRSP patients (9 patients) and IRDS patients (15 patients, Supplementary; acknowledging prior IRDS leakage benchmarking by Zhu et al., *Front Med* 2026).
4. **External Validation 1 (IRDS 15 Patients, Locked in `721707c`)**: Do locked TRSP biomechanical indicators distinguish within-patient correct vs. incorrect movements without retuning?
5. **External Validation 2 (NTU Zenodo `6075092`, Locked in `c010045`)**: Do threshold-free causal-baseline-calibrated kinematic excursions (`02Kinect+IMU`) differ between chronic stroke survivors ($n=14$, age 44–86 yrs) and healthy controls (`pureNormal`, $n=12$, age 25–59 yrs), recognizing age and movement-speed confounding?

---

## 2. Pre-Specified Indicator Definitions, Dual Units & Metric Separation

All clinical metrics are computed **strictly on patient data** (TRSP `P01–P09`, 34 sequences, 20,935 frames; IRDS 15 patients excluding `217`, 1,110 trials). Zero synthetic data or outputs are permitted anywhere in `outputs/` or manuscript text.

### 2.1 Raw Coordinate Scale vs. Study Normalization (Both Units Defined Explicitly)
- **TRSP Raw Scale (`shoulder-width units`)**: Published TRSP `Joint_Positions.csv` files omit physical meter units; direct inspection of unmodified raw files confirms dimensionless 3D coordinates scaled isotropically across $X, Y, Z$ with median inter-shoulder distance $\|p_{\text{ShoulderRight}} - p_{\text{ShoulderLeft}}\|_2 = 1.000$. Native raw displacements are therefore expressed in **`shoulder-width units`** (used in our single-frame kinematic jump rule).
- **Study Indicator Normalization (`torso-normalized units`)**: For `ShElev`, vertical shoulder elevation relative to `SpineShoulder` is divided by each sequence's strictly causal baseline torso length $L_{\text{torso}} = \operatorname{median}_{t \in B} \|p_{\text{SpineShoulder}}(t) - p_{\text{SpineBase}}(t)\|_2$, expressed in **`torso-normalized units`**, where $B = \{0, \dots, K-1\}$ ($K=30$ frames = $1.0\text{ s}$ on TRSP/NTU; $K=15$ frames = $0.5\text{ s}$ on short IRDS trials, Deviation D1).

### 2.2 Locked Biomechanical Indicators (`721707c`)
1. **Shoulder Elevation (`ShElev`, `torso-normalized units`)**:
   $$s_{\text{ShL}}(t) = \frac{y_{\text{ShoulderLeft}}(t) - y_{\text{SpineShoulder}}(t)}{L_{\text{torso}}}, \quad s_{\text{ShR}}(t) = \frac{y_{\text{ShoulderRight}}(t) - y_{\text{SpineShoulder}}(t)}{L_{\text{torso}}}$$
   $$\text{ShElev}_{\text{raw}}(t) = \max(s_{\text{ShL}}, s_{\text{ShR}}), \quad \text{ShElev}_{\text{cal}}(t) = \max\bigl(s_{\text{ShL}}(t) - \operatorname{med}_B s_{\text{ShL}},\; s_{\text{ShR}}(t) - \operatorname{med}_B s_{\text{ShR}}\bigr).$$
2. **Axial Trunk Rotation (`TrRot`, `degrees`)**:
   $$\theta_{\text{yaw}}(t) = \operatorname{atan2}\bigl(z_{\text{ShR}}(t) - z_{\text{ShL}}(t),\; x_{\text{ShR}}(t) - x_{\text{ShL}}(t)\bigr) \times \frac{180}{\pi}, \quad \text{TrRot}_{\text{cal}}(t) = \bigl|\operatorname{wrap}_{[-180,180]}(\theta_{\text{yaw}}(t) - \operatorname{med}_B \theta_{\text{yaw}})\bigr|.$$
3. **Trunk Forward Lean (`LnFwr`, `degrees`)**:
   $$\phi_{\text{fwd}}(t) = \operatorname{atan2}\bigl(-(z_{\text{SS}}(t) - z_{\text{SB}}(t)),\; \max(y_{\text{SS}}(t) - y_{\text{SB}}(t), 10^{-4})\bigr) \times \frac{180}{\pi}, \quad \text{LnFwr}_{\text{cal}}(t) = \phi_{\text{fwd}}(t) - \operatorname{med}_B \phi_{\text{fwd}}.$$

### 2.3 Separation of Initially Locked Metrics (`721707c`) vs. D5 Diagnostic Additions (`c010045`)
- **Originally Locked Primary Metrics (`721707c`)**: Frame-level ROC-AUC, PR-AUC, F1, Sensitivity, Specificity; Event-level (`min_event_frames = 10` [0.33 s], causal debounce `min_alarm_frames = 5` [0.17 s]) Event Detection Rate ($\ge 10$f and $\ge 15$f sensitivity) and False Alarms per Minute (`FA/min`).
- **Diagnostic Metric Additions Added After Initial TRSP Review (Deviation D5, marked `‡` in results tables)**: Pre-Active Event Proportion (`PreActive%`), Post-Onset Detection Latency (strictly newly triggered alarms), NoComp Alarm Time Proportion (`NoComp Alarm Time%`), trivial `Always-Alarm`/`Never-Alarm` baselines, and median per-patient AUC.
- **Sample-Size & Multiplicity Discipline** (exact code-verified patient counts in `manuscript_verified_numbers.json`): `ShElev`: 3 patients / 24 events (exploratory CI); `TrRot`: 5 patients / 38 events; `LnFwr`: **2 patients (`P05, P08`) / 11 events** (descriptive only, no Bootstrap CI); `AnyComp`: 6 patients / 73 events. Holm–Bonferroni step-down adjustment applied to NTU 3 primary indicators (`Holm_p_3Primary`) and IRDS patient-level Wilcoxon tests (`Holm_p_Primary8`, `Holm_p_All12`).

---

## 3. External Validation 2 Protocol: NTU (`Zenodo 6075092`, Locked Prior to Execution in `c010045`)
- Strictly `02Kinect+IMU` (30.0 Hz from `kTime`), comparing 14 right-arm-affected chronic stroke survivors (`unhealthy/`, age 44–86 yrs) vs. 12 healthy controls (`pureNormal/` only, age 25–59 yrs; excluding `mixAbnormal/`), across all 4 tasks (`COMB, RECT, POUR, TAP` [exported filename code `TAB`]; 228 sessions; NTU IRB-2018-03-036).
- 3 pre-specified primary indicators (subject-median across trials of per-trial 95th-percentile excursion from initial 30-frame baseline): `|Δ trunkFrontalTilt|`, `|Δ trunkOrientationY|`, `|Δ rightSide.preShoulderUp|`, plus signed positive shoulder lift as planned secondary check. Subject-level Cliff's $\delta$ (Bootstrap 95% CI, $B=2,000$) and exact Mann–Whitney $U$ with Holm correction across the 3 primary indicators.

---

## 4. Post-Hoc / Exploratory & Sensitivity Analyses (Strictly Separated from Primary Endpoints)

1. **Amplitude Distribution Comparison**: Median differences (never fold multiples) with per-subject medians overlaid across Healthy Scripted ($n=10$), Patient Spontaneous ($n=2\text{–}5$), and Patient `NoComp` ($n=9$).
2. **Threshold–Alarm-Time Tradeoff Curves**: Descriptive sweep (with indicator-specific artifact-removed overlay); never used to retune thresholds.
3. **Post-Hoc Sensitivity 1 — Indicator-Specific Artifact Removal & Non-Circular Jump-Only Control (Refined in v1.3)**:
   - **Rule (i) — Indicator-Specific Jump-Only (strictly non-circular)**: Single-frame Euclidean displacement `> 0.15 shoulder-width units` ($\pm 2$-frame padding) restricted strictly to the anatomical joints used by each indicator:
     - `ShElev` & `TrRot`: `[SpineShoulder, ShoulderLeft, ShoulderRight]`.
     - `LnFwr`: **`[SpineBase, SpineShoulder]` ONLY** (immune to shoulder tracking artifacts).
   - **Rule (i + ii) — Combined (Shoulder Indicators Only)**: Adds `|ShElev_cal| > 0.25 torso-normalized units` solely for `ShElev` and `TrRot` (never `LnFwr`), with explicit caveat that Rule (ii) is circular for `ShElev` and must be interpreted alongside the non-circular `Jump-Only` control.
4. **Post-Hoc Sensitivity 2 — Label-Boundary Timing Offset & ±0.5 s Tolerance Collar (Added in v1.3)**:
   - Quantify `alarm_start − event_onset` and `alarm_end − event_end` (median and range in seconds) across all detected events.
   - Recompute `NoComp Alarm Time%` and `FA/min` after excluding alarm frames/episodes falling within a pre-specified **`±0.5 s` (`±15` frames)** tolerance collar around annotated events of the same class, separating narrow annotation-boundary spillover from true distant false alarms.
5. **Post-Hoc Sensitivity 3 — Construct-Validity Check for Seated Trunk Rotation**:
   - Kinect skeletons lack a scapula-independent direct measure of axial thoracic rotation (seated hips suffer occlusion/drift). As an exploratory contrast, we evaluate a scapula-free midline spine coronal-tilt proxy (`SpineBase → SpineShoulder`, measuring coronal shift rather than true axial twist) under the identical healthy-only pipeline.
6. **Post-Hoc Blinded Clinical Audit (24 Clips)**:
   - Sample 12 longest `NoComp` false alarms (4/class, $\le 2$/patient/class) + 12 ground-truth true positives (4/class) rendered as synchronized 3-view stick-figure GIFs (`CLIP_001`–`CLIP_024`, zero labels/IDs/alarms).
   - **Blinded Rating Procedure**: Clip sampling, rendering, blinding, and custody of `SEALED_ANSWER_KEY.csv` were handled exclusively by Y.S. Two co-author rehabilitation physicians (C.L., The Central Hospital of Wuhan, 2 yrs experience; J.C., Xiangyang Hospital of Traditional Chinese Medicine, 3 yrs experience) rated all 24 clips independently of each other using an isolated local web UI (`scripts/blinded_audit_webapp.py`) and standardized instruction manual (`CLINICAL_RATER_MANUAL.md`), with no access to study results, figures, dataset labels, or algorithm outputs prior to completing ratings.
   - **Unblinding & Artifact Stratification**: Compute Cohen's $\kappa$ (binary & 4-class), report both all `n=24` clips and sensitivity excluding any dual-flagged ungradable artifact clips (`CLIP_004`), stratify consensus rates by overlap with indicator-specific artifact zones, report positive-control confirmation alongside false-alarm confirmation to assess stick-figure readability and reference-label reliability, and interpret the consensus compensation rate in `FalseAlarm` clips strictly as an **upper-bound estimate for the longest false-alarm episodes** (never extrapolated to total alarm time or used to recompute primary false-alarm rates).

---

## 5. Protocol Deviations Log (D1–D8)

| ID | Date | Deviation | Rationale & Handling |
| :--- | :--- | :--- | :--- |
| **D1** | 2026-11-28 | IRDS baseline window set to 15 frames (0.5 s) vs. TRSP 30 frames (1.0 s) | Short single IRDS repetitions (~50–60 frames); 30 frames would consume >50% of the repetition. |
| **D2** | 2026-11-28 | `TrLat_p95` and `ShAsym_p95` evaluated alongside locked 3 indicators on IRDS | Labeled exploratory (no TRSP lateral-lean ground-truth class). |
| **D3** | 2026-11-28 | IRDS internal 15-patient LOSO/leakage audit moved to Supplementary Material | Internal CV is not external validation and overlaps with Zhu et al. (*Front Med* 2026). |
| **D4** | 2026-11-28 | NTU FMA correlation deferred; switched to threshold-free known-groups comparison (`02Kinect+IMU`) | Verified `FeatureExport_pb2.py` lacks FMA scores; incompatible units (`deg` vs `torso units`). Locked in `c010045` before execution. |
| **D5** | 2026-11-28 | Added `PreActive%`, post-onset latency, `NoComp Alarm Time%`, trivial baselines, median per-patient AUC; removed IRDS sample-level MWU $p$-values | Added after inspecting Round-1 TRSP outputs to eliminate continuous-alarm artifacts and ensure subject-level independence; distinguished with `‡` from `721707c` locked metrics. |
| **D6** | 2026-11-28 | Added Holm–Bonferroni multiplicity adjustment (NTU & IRDS), post-hoc tracking-artifact and midline-proxy sensitivity analyses, and post-hoc blinded clinical audit | Added per Round-3 review without altering locked primary endpoints or thresholds. |
| **D7** | 2026-11-28 | Refined artifact removal to be **indicator-specific** with non-circular `Jump-Only` control; added label-boundary offset & `±0.5 s` tolerance sensitivity and clinical audit artifact stratification | Added per Round-4 review after Fig S1 showed shoulder-only artifacts erroneously removed clean `P08` `LnFwr` events and Fig 2B revealed ~0.3–0.5 s boundary spillover. |
| **D8** | 2026-11-29 | Documented actual clinical audit raters as two co-author rehabilitation physicians (C.L., 2 yrs; J.C., 3 yrs) rather than external raters, with blinding/key custody handled exclusively by Y.S., and removed unused pre-rating calibration wording | Recorded transparently on 2026-11-29. Both raters completed separate, isolated in-person sessions on the local web app (`scripts/blinded_audit_webapp.py`, which isolates `Rater1_*` and `Rater2_*` views and writes directly to the de-identified file `outputs/clinical_audit/blinded_rating_sheet.csv`, committed in `84bdce8`). |
