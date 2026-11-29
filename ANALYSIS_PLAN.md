# Version-Controlled Statistical & Biomechanical Analysis Plan (v1.5 – Patient-Level Calibration D9 Lock)

> **Working Title**: *Detectors tuned on simulated compensation transfer poorly to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation*  
> **Version-Controlled Lock Commits** *(note: local Git commits document chronological analysis locking and are mirrored to GitHub + archived on Zenodo; not claimed as formal third-party pre-registration)*:
> - `721707c32861413b937cb464a0d5de683172283c` (`721707c`): v1.0 locked prior to IRDS External Validation 1  
> - `c010045865730b219350b512fa1a6e601e84d663` (`c010045`): v1.1 locked prior to NTU External Validation 2  
> - **v1.5 Lock Commit (this commit, 2026-11-29)**: Locks **Deviation D9 (Patient-Level Calibration & Dose–Response Protocol)** together with the pre-execution label-only TRSP sequence distribution table prior to writing or running any D9 calibration code.
> **v1.5 Update Date**: 2026-11-29 (Appends Section 6 locking Deviation D9 — patient-level threshold calibration and calibration-duration dose–response on TRSP — conceived after reviewing primary zero-shot results and locked prior to execution.)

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

## 5. Protocol Deviations Log (D1–D9)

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
| **D9** | 2026-11-29 | Added pre-specified **Patient-Level Calibration & Calibration-Duration Dose–Response** study on TRSP (`P01–P09`) to test whether patient-specific threshold calibration improves detection–alarm trade-offs and how much calibration data is required | Conceived after inspecting primary zero-shot transfer results, and **locked in this v1.5 Git commit prior to writing or executing any calibration code** (only ground-truth label distributions were audited beforehand to verify split feasibility). Complete locked specification in Section 6. |

---

## 6. Locked Patient-Level Calibration Protocol (Deviation D9 — Locked Prior to Execution in v1.5)

### 6.1 Pre-Execution Label-Only TRSP Audit (Zero Detector Outputs Inspected)
- **Cohort**: All 9 TRSP stroke patients (`P01–P09`, 34 sequences, 20,935 frames).
- **Deterministic Split Rule**: Sequences within each patient are ordered **deterministically (alphabetical by task condition label; acquisition order is not available in TRSP)**.
  - **Calibration set (`CAL`)**: `seq[0]` (9 sequences, **4,731 frames** total).
  - **Evaluation set (`EVAL`)**: `seq[1..end]` (25 sequences, **16,204 frames** total; **491.1 s** NoComp; `4,731 + 16,204 = 20,935`).
- **Strict Leakage Guard**: `CAL` frames never enter `EVAL`. Every strategy (`C0`, `C1-free`, `C1-floor`, `C1-unlabeled`, `C2`, `C3`) is evaluated strictly on the identical held-out `EVAL` set (`seq[1..end]`).

| Patient | `CAL = seq[0]` (`condition`) | `CAL` Total (f / s) | `CAL` Post-Baseline (`t≥30`) NoComp (f / s) | `CAL` Pos. Events (≥10f) | `EVAL = seq[1..end]` (seqs / f / NoComp s) | `EVAL` Pos. Events (≥10f) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **P01** | `Rch_Sd2Sd_Bck_L_1` | 698 / 23.3 s | 668 / 22.3 s | 0 | 3 / 2,142 / 71.4 s | 0 |
| **P02** | `Rch_Fwr_Bck_L` | 354 / 11.8 s | 324 / 10.8 s | 0 | 3 / 1,402 / 39.6 s | ShElev 4, TrRot 5 |
| **P03** | `Rch_Fwr_Bck_L` | 495 / 16.5 s | 401 / 13.4 s | ShElev 5 | 3 / 1,481 / 44.0 s | ShElev 6 |
| **P04** | `Rch_Fwr_Bck_L` | 403 / 13.4 s | 373 / 12.4 s | 0 | 3 / 2,115 / 59.1 s | TrRot 10 |
| **P05** | `Rch_Fwr_Bck_L` | 675 / 22.5 s | 471 / 15.7 s | LnFwr 7 | 3 / 1,621 / 40.9 s | TrRot 14 |
| **P06** | `Rch_Fwr_Bck_L` | 447 / 14.9 s | 417 / 13.9 s | 0 | 4 / 3,528 / 117.6 s | 0 |
| **P07** | `Rch_Fwr_Bck_L` | 743 / 24.8 s | 713 / 23.8 s | 0 | 2 / 1,518 / 50.6 s | 0 |
| **P08** | `Rch_Fwr_Bck_L_1` | 676 / 22.5 s | 580 / 19.3 s | ShElev 3 (LnFwr 4f/0ev) | 3 / 2,188 / 62.3 s | ShElev 6, TrRot 5, LnFwr 4 |
| **P09** | `Rch_Sd2Sd_Bck_L_1` | 240 / 8.0 s | 168 / 5.6 s | TrRot 2 | 1 / 209 / 5.6 s | TrRot 2 |
| **Total** | **9 sequences** | **4,731 f** | **4,115 f** | ShElev 8, TrRot 2, LnFwr 7 | **25 seqs / 16,204 f / 491.1 s** | **ShElev 16 (3 pts), TrRot 36 (5 pts), LnFwr 4 (1 pt)** |

### 6.2 Scope & Pre-Specified Calibration Strategies
- **Primary Detectors Calibrated**: Strictly the **3 causal 30-frame baseline-calibrated single biomechanical indicators** (`ShElev`, `TrRot`, `LnFwr`; definitions locked in `721707c`) with identical 5-frame causal debounce. **`AnyComp` is explicitly excluded from D9.**
- **Pre-Specified Strategies (all evaluated on identical `EVAL`)**:
  1. **`C0` (Healthy Locked Threshold — Control)**: Locked healthy Youden's $J$ thresholds from `721707c` (`ShElev = 0.038`, `TrRot = 9.22°`, `LnFwr = 9.32°`).
  2. **`C1-free` (Primary Calibration Strategy — Unfloored Normal-Segment Quantile)**: $\tau_{i,c} = Q_{95}(\text{CAL}_{i,\text{NoComp},t \ge 30})$. Allows patient-specific thresholds to move **either higher or lower** than `C0`. Operational requirement: requires a therapist-confirmed normal-movement segment (operationalized as `NoComp`-labeled frames after the 0–1 s baseline); no compensation-type labels required. Quantile sensitivity: **$Q_{90}$** and **$Q_{99}$**.
  3. **`C1-floor` (Conservative-Deployment Sensitivity)**: $\tau_{i,c} = \max\bigl(\tau^{\text{healthy}}_c,\; Q_{95}(\text{CAL}_{i,\text{NoComp},t \ge 30})\bigr)$ (sensitivity: $Q_{90}, Q_{99}$). Because $\tau \ge \tau^{\text{healthy}}$, false-alarm burden and event detection are directionally constrained relative to `C0`; therefore designated a sensitivity analysis rather than primary comparison.
  4. **`C1-unlabeled` (Zero-Label Sensitivity)**: $\tau_{i,c} = Q_{95}(\text{CAL}_{i,\text{all},t \ge 30})$, computed across **all** post-baseline frames of `seq[0]` without using any labels (closest to completely unannotated clinical calibration). Sensitivity: $Q_{90}, Q_{99}$.
  5. **`C2` (Labeled Patient-Specific Youden's $J$ — Case-Level Descriptive Only)**: Maximize Youden's $J$ across 120 quantile candidates on patient $i$'s `CAL` sequence (`seq[0]`), executable **only** when `CAL` contains ≥1 positive event (≥10f) for that class (`TrRot`: $n=1$ [`P09`]; `ShElev`: $n=2$ [`P03, P08`]; `LnFwr`: $n=0$). Reported strictly as individual case values with **no Bootstrap CIs, no statistical inference, and no inclusion in primary comparative claims**; its low executability is itself reported as a practical deployment finding.
  6. **`C3` (Cross-Patient LOSO Population Threshold)**: Maximize Youden's $J$ across 120 quantile candidates pooled over the **other 8 patients' complete sequences** (both their `CAL` and `EVAL` sequences, strictly excluding all sequences of target patient $i$), then applied to patient $i$'s `EVAL` set.
- **Pre-Specified Secondary Analysis (Frozen Deep Model — Descriptive Only)**: Apply identical threshold-only calibration (`C0`, `C1-free(Q95)`, `C1-floor(Q95)`, `C1-unlabeled(Q95)`, `C3`) to the **frozen healthy-trained `ST-GCN Only`** predicted class probabilities (zero weight retraining; `Biomech-STGCN` excluded to control multiplicity; reported descriptively).
- **Pre-Specified Pre-Calibration Artifact Sensitivity**: Primary D9 does **not** remove tracking artifacts from `CAL` before computing quantiles (reflecting uncurated clinical deployment). A pre-specified sensitivity applies the non-circular indicator-specific `Jump-Only` filter (Section 4.3) to `CAL` frames prior to computing `C1-free(Q95)` and `C1-unlabeled(Q95)`.

### 6.3 Calibration-Duration Dose–Response Protocol
- Evaluate `C1-free(Q95)` (plus `Q90`, `Q99`, and `C1-unlabeled(Q95)` sensitivity) across five calibration durations within `CAL` (`seq[0]`, strictly after frame 30 baseline): **`3 s (90 f), 5 s (150 f), 10 s (300 f), 15 s (450 f), full CAL (5.6–23.8 s)`**.
- **Exact leading-frame definition**: "First $T$ seconds of `NoComp` frames" means the first $T \times 30$ `NoComp`-labeled frames in chronological frame order within `seq[0][30:]` (frames are **not** required to be contiguous; right-censored at all available post-baseline `NoComp` frames when a patient has $< T \times 30$ frames).
- **Full-duration patient counts annotated on every dose point**: `3 s: 9/9`, `5 s: 9/9`, `10 s: 8/9`, `15 s: 4/9` (`P01, P05, P07, P08`), `full CAL: 9/9`.
- **Pre-Specified Uncensored-Subset Sensitivity**: Re-plot the dose–response curve restricted to the **4 patients who reach ≥15 s** (`P01, P05, P07, P08`; TrRot positive in `EVAL`: `P05, P08`; ShElev positive: `P08`) to verify whether late-curve flattening reflects true saturation versus right-censoring dilution.
- **Short-Window Quantile Caveat**: At `3 s` (90 frames), $Q_{99}$ is effectively the sample maximum and inherently unstable; noted a priori.

### 6.4 Endpoints, Primary Comparison & Statistical Rules
- **Metrics (identical to main analysis)**: Event Detection Rate (≥10 frames), NoComp Alarm Time%, FA/min, Frame F1, PreActive%, Post-Onset Latency, and composite **Operating Tradeoff Index** ($\text{Event Detection Rate} - \text{NoComp Alarm Time proportion}$).
- **Pre-Specified Primary Comparison**: Paired difference **`C1-free(Q95) − C0`** on **`TrRot`** (`n = 5` positive patients / `36` events in `EVAL`; all `9` patients for NoComp alarm time), evaluated jointly on three co-primary paired outcomes:
  1. `Δ NoComp Alarm Time%`
  2. `Δ Event Detection Rate (≥10f)`
  3. **`Δ Frame F1`** (composite balance metric distinguishing true trade-off improvement from sliding along the same operating curve, reported alongside `Δ Operating Tradeoff Index`).
- `ShElev` (`n = 3` positive patients / `16` events in `EVAL`): exploratory Bootstrap CIs.
- `LnFwr` (`n = 1` positive patient `P08` / `4` events in `EVAL`): descriptive only, no Bootstrap CIs.
- **Inference**: Subject-clustered percentile Bootstrap (`B = 1,000`, `seed = 42`, skipping empty-positive resamples via finite-value filtering).
- **No arbitrary "clinically acceptable zone"** is drawn on any figure.

### 6.5 Pre-Specified Limitations
1. `CAL` and `EVAL` come from the same recording session; cross-day sensor/posture drift in longitudinal clinical use will likely be larger, so within-session calibration results represent an optimistic upper bound.
2. Alphabetical ordering by task label does not necessarily match true chronological acquisition order (unavailable in TRSP).
3. For 7/9 patients `CAL` (`seq[0]`) is forward reaching (`Fwr`) whereas `TrRot` occurs mainly during side-to-side reaching (`Sd2Sd`), making `C1` a cross-task patient calibration test.
4. Small per-patient event counts in `EVAL` produce wide CIs; all positive, null, or negative calibration outcomes will be reported transparently without post-hoc protocol modification.


---

## 7. Deviation D10 — Same-Task Single-Clip Calibration Sensitivity (ANALYSIS_PLAN.md v1.6, Locked Pre-Execution)

**Status**: LOCKED prior to writing or executing any D10 calibration code (recorded in Additional file 1, Supplementary Note S1).

### 7.1 Rationale
In D9, the calibration clip (`CAL`, alphabetical `seq[0]`) was forward reaching (*Rch_Fwr_Bck*) for 7/9 patients, while `TrRot` events occur mainly during side-to-side reaching (*Rch_Sd2Sd_Bck*). The null D9 result could therefore reflect task mismatch between `CAL` and `EVAL` rather than a limit of single-clip calibration itself. The D9 evidence against this explanation rests on two patients (`P01`, `P09`). D10 tests task-matched calibration directly. D10 was conceived after the D9 results were known and is a descriptive sensitivity analysis. It does not replace or modify the D9 primary comparison.

### 7.2 Data and Eligibility
- **Cohort**: TRSP stroke patients `P01–P09`, all frames, same preprocessing as D9 (no changes to indicators, causal 30-frame baseline, event definition ≥10 frames, debounce ≥5 frames).
- **Task families**: `Sd2Sd` = sequences whose task label begins `Rch_Sd2Sd_Bck`; `Fwr` = sequences whose task label begins `Rch_Fwr_Bck`.
- **`D10-Sd2Sd` (primary D10 analysis; indicator `TrRot`)**: patients with ≥2 `Sd2Sd` sequences.
- **`D10-Fwr` (secondary; indicators `ShElev` and `LnFwr`)**: patients with ≥2 `Fwr` sequences.
- Before running any calibration, the script writes the eligibility table (patient, task family, sequence list, `CAL` sequence, `EVAL` sequences, post-baseline `NoComp` seconds in `CAL`, positive events in `EVAL` per indicator) to `outputs/tables/d10_eligibility.csv`. This table is reported in full regardless of results.

### 7.3 Split Rule
Within each eligible patient and task family, order that family's sequences alphabetically by task condition label (same rule as D9). `CAL` = the first sequence; `EVAL` = all remaining sequences of the same family. Sequences from the other task family are not used. `CAL` and `EVAL` never share a sequence.

### 7.4 Strategies
Same definitions as D9, restricted to same-task `CAL`:
- **`C0`**: locked healthy thresholds (`ShElev` 0.038, `TrRot` 9.22°, `LnFwr` 9.32°), evaluated on the D10 `EVAL` set.
- **`C1-free Q95`**: Q95 of `CAL` post-baseline ($t \ge 30$) `NoComp` frames.
- **`C1-floor Q95`**: $\max(\text{C0}, \text{C1-free Q95})$.
No `C2` or `C3`. No quantile, duration, or Jump-Only sensitivities.

### 7.5 Outcomes and Reporting
- **Per patient**: threshold, `EVAL` NoComp alarm %, FA/min, event detection (≥10 f), Frame F1 for `C0`, `C1-free`, and `C1-floor`.
- **Pooled across eligible patients**: the same metrics, with paired deltas `C1-free − C0` and `C1-floor − C0`.
- **Inference**: subject-clustered percentile bootstrap (`B = 1,000`, `seed = 42`) only if the indicator has ≥5 eligible patients with ≥1 `EVAL` event. Otherwise descriptive only, without CIs.
- All eligible patients are reported, including those with zero `EVAL` events (alarm-time metrics only).

### 7.6 Interpretation Rule (Fixed Before Running)
- If `C1-free Q95` reduces `EVAL` NoComp alarm time without reducing event detection in a majority of eligible positive patients for `TrRot`, the manuscript will state that task-matched calibration is a candidate remedy that warrants prospective testing, and the D9 conclusion will be narrowed to cross-task or task-unspecified single-clip calibration.
- Otherwise, the manuscript will state that the D9 null result also held under task-matched calibration in the eligible patients.
- Either way, results go in Results (D9 section, one paragraph), Additional file 1 (new Supplementary Table S5), and one sentence each in the Discussion and Limitations (4).

### 7.7 Outputs
`outputs/tables/d10_eligibility.csv`, `outputs/tables/d10_same_task_per_patient.csv`, `outputs/tables/d10_same_task_pooled.csv`, plus the D10 entries added to `outputs/tables/manuscript_verified_numbers.json`.
