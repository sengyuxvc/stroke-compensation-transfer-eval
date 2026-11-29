---
bibliography: references.bib
csl: biomed-central.csl
link-citations: true
---

%% Title Brief patient-level threshold calibration did not rescue skeleton-based compensation detection after stroke: healthy-simulation transfer, single-clip calibration, and alarm burden

%% Author Can Liu¹ (ORCID: 0009-0001-1886-1824), Jinkui Cao², Yu Sheng³,⁴* (ORCID: 0009-0003-1624-3760)

%% Author ¹ Department of Rehabilitation, The Central Hospital of Wuhan, Tongji Medical College, Huazhong University of Science and Technology, Wuhan, China\
² Xiangyang Hospital of Traditional Chinese Medicine, Xiangyang, China\
³ School of Basic Medical Sciences, Chengdu University of Traditional Chinese Medicine, No. 1166 Liutai Avenue, Wenjiang District, Chengdu 611137, Sichuan, China\
⁴ Department of Dermatology and Cosmetology, Chongqing Traditional Chinese Medicine Hospital (The First Affiliated Hospital of Chongqing University of Chinese Medicine), No. 6 Panxi Seventh Branch Road, Liangjiang New Area, Chongqing 400021, China

%% Author Author emails: Can Liu (13281125075@163.com); Jinkui Cao (18408254540@163.com); Yu Sheng (shengyuxv@126.com)\
*Corresponding author: Yu Sheng (shengyuxv@126.com)

%% Abstract Title Abstract

%% Abstract **Background:** Markerless skeleton-based detectors for post-stroke upper-limb compensation are often tuned on healthy volunteers simulating exaggerated movements and transfer poorly to patients. We quantified real-time alarm burden under healthy-tuned thresholds, examined why transfer fails, and tested whether brief single-clip patient calibration or cross-patient thresholds improve detection.

%% Abstract **Methods:** Following STARD 2015 and relevant TRIPOD+AI items, with analysis plans locked in version control, we evaluated causal biomechanical indicators, tabular classifiers (RF, GBDT, MLP), and causal graph networks (ST-GCN, Biomech-STGCN) tuned on healthy controls (H01–H10) and tested zero-shot on stroke patients (P01–P09; 34 sequences, 20,935 frames) in the Toronto Rehab Stroke Pose (TRSP) dataset. Under a locked within-session protocol (Deviation D9), each patient's alphabetically first sequence (4,731 frames; 5.6–23.8 s post-baseline non-compensatory [NoComp] data) calibrated unfloored normal-segment quantiles (C1-free Q95, primary; plus Q90/Q99, floored C1-floor, zero-label C1-unlabeled, labeled C2, and cross-patient leave-one-subject-out C3), evaluated on the remaining 25 sequences (16,204 frames) at calibration durations from 3 s to the full clip. Secondary analyses audited random-split leakage and two external cohorts (NTU 02Kinect+IMU, N = 26; IntelliRehabDS, n = 15 patients).

%% Abstract **Results:** Healthy-tuned zero-shot transfer yielded frame-level F1 of 0.000–0.278 and 2.6%–47.9% NoComp alarm time (2.92–18.56/min). Healthy scripted compensations exceeded spontaneous patient compensations (+19.11° forward lean, +5.06° axial trunk rotation, +0.05 torso-normalized units shoulder elevation). On held-out TRSP evaluation, unfloored single-clip patient calibration did not improve axial trunk rotation over healthy thresholds (C1-free Q95 minus C0: ΔNoComp alarm +3.9% [95% CI −12.0% to +16.8%], Δevent detection −0.028 [−0.245 to +0.243], ΔF1 −0.034 [−0.137 to +0.069]). Conservative floored calibration reduced rotation NoComp alarm time (13.7% to 7.9%) at the cost of detection (0.611 to 0.500; F1 0.247), and cross-patient thresholds worsened F1 (0.175) and inflated shoulder-elevation alarms to 46.0%. Random frame splits inflated patient AUC by +0.35 to +0.89 (0.962–0.998), and NTU stroke survivors showed similarly modest spontaneous forward-lean excursions (7.42° vs. 5.40° healthy, Holm p = 0.0252).

%% Abstract **Conclusions:** Neither healthy-simulated thresholds nor brief single-clip patient calibration yielded clinically usable detection. Threshold adjustment only moved detectors along the same detection–alarm trade-off; better proximal compensation monitoring will likely depend on more discriminative sensing or features.

%% Keywords **Keywords:** stroke rehabilitation; compensatory movement detection; patient-level calibration; alarm burden; skeleton tracking; Kinect v2; data leakage; STARD 2015

{{< pagebreak >}}

# Background

Upper-limb motor impairment affects more than two-thirds of acute stroke survivors worldwide and leaves many with persistent functional limitations [@feigin2022; @lawrence2001; @kwakkel2003]. During reaching and daily activities, individuals with hemiparesis frequently recruit proximal compensatory strategies (most commonly ipsilateral shoulder elevation, axial trunk rotation, and trunk forward lean) to substitute for reduced shoulder–elbow coordination and distal weakness [@levin2009; @cirstea2000; @altmurphy2011]. Neurorehabilitation consensus frameworks distinguish behavioral restitution from behavioral compensation [@levin2009; @schwarz2019; @kwakkel2019], because habitual reliance on proximal compensation can constrain long-term motor recovery and contribute to secondary shoulder pain, whereas restricting excessive trunk displacement during task-specific training improved arm-joint recovery in some patients [@michaelsen2006].

Delivering continuous movement-quality feedback outside therapist supervision has motivated markerless 3D skeleton tracking with depth cameras (such as Microsoft Kinect v2) and consumer webcams [@otte2016; @clark2019; @capecci2016; @mousavihondori2014]. In foundational work on the Toronto Rehab Stroke Pose (TRSP) dataset, Taati et al. [@taati2012], Dolatabadi et al. [@dolatabadi2017], and Zhi et al. [@zhi2018] showed that automated compensation detection transfers poorly from healthy volunteers simulating compensations to stroke patients: Zhi et al. [@zhi2018] reported strong detection in healthy volunteers for trunk forward lean (AUC 0.98, F1 0.82) and moderate detection for trunk rotation (AUC 0.77, F1 0.57), but poor shoulder-elevation detection (AUC 0.66, F1 0.07) and low frame-level F1 across all classes in stroke patients. Recent studies exploring pressure sensing [@cai2019; @cai2020], weakly supervised post-stroke video classifiers (SERE; Cóias et al. [@coias2025]), consumer-webcam deep models validated against optical motion capture (Unger et al. [@unger2025], where raw keypoints plateaued near 50% cross-subject accuracy), and multi-dataset leakage-controlled benchmarks (Rehab-Pile [@ismailfawaz2025]; IntelliRehabDS [IRDS] [@zhu2026]) report the same cross-subject generalization problem and the optimistic bias produced by non-subject-disjoint splits [@saeb2017; @kapoor2023].

Because healthy-to-patient transfer is known to degrade, the questions that matter for deployment are why healthy thresholds fail and whether calibrating thresholds on a patient's own data can recover performance. Three questions remain open: (1) how large is the real-time false-alarm burden when healthy-tuned biomechanical and deep models run on spontaneous post-stroke movement, and why does frame-level ROC-AUC diverge from alarm burden; (2) how much of the transfer failure comes from kinematic amplitude mismatch, and how much from sensor tracking artifacts, narrow label boundaries, or reference-label uncertainty; and (3) if clinicians record a brief patient calibration clip, or use thresholds pooled from other patients, how much patient data is needed, and does recalibration improve the detection–alarm trade-off?

We addressed these questions in a leakage-controlled evaluation on TRSP and two corroborating public cohorts (NTU and IRDS), with analysis plans locked in version control. Our objectives were to: (1) quantify the real-time alarm burden of healthy-tuned causal biomechanical indicators and ML/DL comparators on TRSP stroke patients, extending Zhi et al. [@zhi2018]; (2) identify the mechanisms of transfer failure, focusing on amplitude mismatch and baseline-posture overlap; (3) evaluate pre-specified patient-level threshold calibration strategies (unfloored and floored normal-segment quantiles, zero-label calibration, labeled case-level calibration, and cross-patient thresholds) and calibration-duration dose–response curves (3 s to full clip); and (4) report event detection together with non-compensatory false-alarm time and audit subject-disjoint leakage.

# Methods

## Study design and version-controlled analysis plan

We conducted a retrospective, leakage-controlled diagnostic accuracy and calibration study reported according to STARD 2015 [@bossuyt2015] (Additional file 2) and the relevant TRIPOD+AI items [@collins2024] (Additional file 3) for supervised comparator models. To prevent post hoc threshold retuning and selective reporting, we kept the analysis plan (*ANALYSIS_PLAN.md*) under Git version control, mirrored on GitHub and archived on Zenodo. The commits give a timestamped audit trail; the plan was not registered with a third-party registry. Commit 721707c (28 November 2026) locked the biomechanical indicator definitions, healthy-only TRSP thresholds, and original primary metrics before IRDS evaluation. Commit c010045 (28 November 2026) locked the NTU threshold-free known-groups protocol and added alarm-burden metrics after initial TRSP inspection (Deviation D5: pre-active event proportion, post-onset latency, non-compensatory [NoComp] alarm time proportion, trivial baselines, and median per-patient AUC). Commit 8e330cd (29 November 2026, *ANALYSIS_PLAN.md* v1.5) locked Deviation D9 (patient-level calibration and calibration-duration dose–response) and the TRSP per-sequence label audit table before any calibration code was written or run. We conceived D9 after inspecting the primary zero-shot results and executed it without modifying the locked plan (Git timeline in Additional file 1: Supplementary Note S1).

## Data sources, eligibility flow, and reference standards

Three publicly available, de-identified 3D upper-limb rehabilitation datasets were included (Figure 1, Table 1).

**Primary cohort: Toronto Rehab Stroke Pose (TRSP) dataset** [@dolatabadi2017; @zhi2018]: Seated upper-limb robotic reaching sequences recorded at 30 Hz with Microsoft Kinect v2 (25 skeletal joints; approved by the Toronto Rehabilitation Institute – University Health Network Research Ethics Board [TRI-UHN REB] with written informed consent [@zhi2018]). Duplicate files under *robot/data_new/* (byte-identical to *data_new/*) were removed before analysis. All 19 participants were retained: 10 healthy controls (H01–H10; 115 sequences, 49,910 frames; mean age 31 ± 9.48 years, 5 women) performing scripted non-compensatory and simulated compensatory movements, and 9 post-stroke patients (P01–P09; 34 sequences, 20,935 frames; mean age 52 ± 13.58 years, 5 women; subacute or chronic stage; Chedoke-McMaster Stroke Assessment [CMSA] stages 2–6 [@zhi2018]) performing spontaneous forward (*Rch_Fwr_Bck*) and side-to-side (*Rch_Sd2Sd_Bck*) reaching. Published raw *Joint_Positions.csv* files use dimensionless isotropic 3D coordinates (arm-length ratios X = 1.007, Y = 0.993, Z = 1.004) with median inter-shoulder distance 1.000 (hereafter *shoulder-width units*). Patient compensatory postures were labeled manually frame by frame [@zhi2018]; the source publications do not report annotator qualifications, blinding, or inter-rater reliability [@dolatabadi2017; @zhi2018]. Numerical class encoding (1 = NoComp, 2 = ShElev, 3 = TrRot, 4 = LnFwr) was verified against scripted healthy folders. Three patients (P01, P06, P07) had zero annotated compensation frames; across all 34 patient sequences, code-verified positive patient counts and contiguous events ≥10 frames (≥0.33 s) were: ShElev = 3 patients (P02, P03, P08; 519 frames, 24 events), TrRot = 5 patients (P02, P04, P05, P08, P09; 1,023 frames, 38 events), LnFwr = 2 patients (P05, P08; 290 frames, 11 events), and AnyComp = 6 patients (1,832 frames, 73 events).

**Corroborating cohort 1: NTU Repetitive Motion Capture dataset** [@jatesiktat2022]: Extracted upper-limb kinematic features from 26 subjects performing four repetitive tasks (COMB, RECT, POUR, and TAP; exported filename code TAB; Nanyang Technological University Institutional Review Board IRB-2018-03-036). Because *trunkFrontalTilt* was zero-valued in *01KinectAlone* and *03Marker-based*, locked protocol c010045 used only *02Kinect+IMU* (30.0 Hz; 324 raw sessions). Excluding 96 simulated-anomaly sessions (*mixAbnormal/*) from the 12 healthy controls left 228 sessions: 14 right-arm-affected stroke survivors (*unhealthy/*; 6 men, 8 women; age 44–86 years; 13 chronic >6 months, 1 subacute [NAH]; cohort Fugl-Meyer upper-extremity shoulder–elbow–coordination sub-score 19–41/42 excluding wrist and hand [@jatesiktat2022]) versus 12 healthy controls (*pureNormal/*; 5 men, 7 women; age 25–59 years; comprising both normal-pace [*normal*] and varied-pace [*normalV*] non-anomalous trials). Per-subject FMA scores are not released and the cohorts are not age-matched, so we used NTU for a threshold-free known-groups comparison of spontaneous excursion magnitudes (Deviation D4).

**Corroborating cohort 2: IntelliRehabDS (IRDS)** [@miron2021]: Single-repetition Kinect v2 skeleton files from *Simplified/*. Excluding interrupted Subject 217 (61 trials) and ambiguous CorrectLabel = 3 (12 trials) from 30 raw subject IDs (ID 208 absent) left 29 subjects (15 rehabilitation patients [IDs 201–207, 209–216; 1,110 trials: 596 correct, 514 incorrect; mean age 43 years; mixed cohort: 5 stroke, 5 spinal cord injury, 1 brain injury, 1 other neurological, 3 orthopedic/amputation] [@miron2021] and 14 healthy controls summarized descriptively only). IRDS is predominantly non-stroke and labels generic movement correctness, not proximal compensation, so full IRDS zero-shot and internal leakage results are reported in Additional file 1 (Supplementary Table S3); Zhu, Xiang, and Tian [@zhu2026] have published a leakage-controlled IRDS benchmark.

%% Table Caption **Table 1.** Baseline characteristics and reference standards across the three public cohorts.

| Cohort & Role | Groups Included (Analyzed Units) | Age & Sex (Source) | Clinical Status / Severity (Source) | Capture System & Tasks | Reference Standard & Reliability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TRSP (Primary Zero-Shot, D9 Calibration & LOSO) [@dolatabadi2017; @zhi2018] | 10 healthy (115 seqs, 49,910 f); 9 stroke (34 seqs, 20,935 f; D9 split: 9 CAL [4,731 f] / 25 EVAL [16,204 f]) | Healthy: 31 ± 9.48 yrs (5 F); Stroke: 52 ± 13.58 yrs (5 F) [@zhi2018] | Subacute/chronic stroke; CMSA stages 2–6 [@zhi2018]; per-subject scores not released | Kinect v2 (30 Hz); seated robotic reaching (forward, side-to-side) | Healthy: scripted; Stroke: manual frame labels [@zhi2018]; rater credentials, blinding & reliability not reported |
| NTU (Corroboration: Known-Groups) [@jatesiktat2022] | 14 stroke (*unhealthy/*); 12 healthy (*pureNormal/*: *normal* & *normalV*); 228/324 sessions (96 *mixAbnormal/* excluded) | Healthy: 25–59 yrs (7 F); Stroke: 44–86 yrs (8 F) (*README.md* [@jatesiktat2022]) | Right-arm affected; 13 chronic (>6 mo), 1 subacute (NAH); FMA-UE shoulder–elbow–coordination sub-score 19–41/42 excl. wrist/hand [@jatesiktat2022] | *02Kinect+IMU* (30.0 Hz); 4 tasks: COMB, RECT, POUR, TAP (code TAB) | Known-groups disease status (stroke vs. healthy *pureNormal*); NTU IRB-2018-03-036 |
| IRDS (Supplementary ExtVal: Locked Zero-Shot) [@miron2021] | 15 patients (IDs 201–207, 209–216; 1,110 trials: 596 correct, 514 incorrect); 14 healthy descriptive only (1,406 trials) | Patients: mean 43 yrs (sex not reported); Healthy: mean 26 yrs [@miron2021] | Mixed neuro/ortho rehab: 5 stroke, 5 SCI, 1 TBI, 1 other neuro, 3 ortho/amputation [@miron2021] | Kinect v2 (~30 Hz); 9 standardized rehab gestures (*Simplified/*) | Two independent annotators (88% initial agreement); 290 discrepant trials revisited for final label |

%% Table Note Abbreviations: CAL, calibration set; CMSA, Chedoke-McMaster Stroke Assessment; EVAL, held-out evaluation set; ExtVal, external validation; FMA-UE, Fugl-Meyer Assessment of Upper Extremity; IMU, inertial measurement unit; IRB, institutional review board; LOSO, leave-one-subject-out; SCI, spinal cord injury; TBI, traumatic brain injury.

## Causal biomechanical indicators and healthy-tuned comparators

All skeletal coordinates follow the verified Kinect v2 convention (*X*: left-to-right, *Y*: vertical upward, *Z*: depth away from camera). To guarantee zero future lookahead, personal baseline calibration used exclusively the fixed initial segment $B = \lbrace 0, 1, \ldots, K - 1 \rbrace$ of each sequence ($K = 30$ frames = 1.0 s on TRSP and NTU; $K = 15$ frames = 0.5 s on short ~50–60-frame IRDS trials, Deviation D1). *Shoulder-width units* denote native TRSP raw units (median inter-shoulder distance 1.000, used only for the single-frame joint-jump filter), whereas *torso-normalized units* divide displacements by each sequence's causal baseline torso length $L_{\text{torso}} = \operatorname{median}_{t \in B} \|p_{\text{SpineShoulder}}(t) - p_{\text{SpineBase}}(t)\|_2$.

Three interpretable biomechanical indicators were locked in commit 721707c (abbreviating Kinect v2 joints as L = ShoulderLeft, R = ShoulderRight, S = SpineShoulder, and P = SpineBase/pelvis, with baseline median $\tilde{q} = \mathrm{median}_{u \in B}\, q(u)$). Shoulder Elevation (ShElev, torso-normalized units) was defined in @eq-shelev-rel and @eq-shelev-cal:

$$s_k(t) = \frac{y_k(t) - y_S(t)}{L_{\mathrm{torso}}}, \quad k \in \{L, R\}$$ {#eq-shelev-rel}

$$\mathrm{ShElev}_{\mathrm{cal}}(t) = \max_{k \in \{L, R\}}\bigl(s_k(t) - \tilde{s}_k\bigr)$$ {#eq-shelev-cal}

Axial Trunk Rotation (TrRot, degrees) was defined in @eq-trrot-raw and @eq-trrot-cal as the wrapped horizontal-plane shoulder yaw angle $\theta(t)$ relative to its causal baseline median $\tilde{\theta}$:

$$\theta(t) = \mathrm{atan2}(z_R(t) - z_L(t),\; x_R(t) - x_L(t)) \cdot \frac{180}{\pi}$$ {#eq-trrot-raw}

$$\mathrm{TrRot}_{\mathrm{cal}}(t) = \bigl|\mathrm{wrap}_{[-180,180]}(\theta(t) - \tilde{\theta})\bigr|$$ {#eq-trrot-cal}

Trunk Forward Lean (LnFwr, degrees) was defined in @eq-lnfwr-raw and @eq-lnfwr-cal as the signed sagittal-plane forward flexion angle $\phi(t)$ relative to its causal baseline median $\tilde{\phi}$:

$$\phi(t) = \mathrm{atan2}(-(z_S(t) - z_P(t)),\; \max(y_S(t) - y_P(t), 10^{-4})) \cdot \frac{180}{\pi}$$ {#eq-lnfwr-raw}

$$\mathrm{LnFwr}_{\mathrm{cal}}(t) = \phi(t) - \tilde{\phi}$$ {#eq-lnfwr-cal}

Uncalibrated versions used $\max(s_L(t), s_R(t))$, $|\theta(t)|$, and $\phi(t)$ directly.

In primary TRSP zero-shot evaluation, all model weights, scalers, and binary operating thresholds were learned only on healthy controls (H01–H10) by maximizing Youden's *J* (sensitivity + specificity − 1) [@youden1950] across 120 quantile candidates (locked causal single-indicator thresholds: ShElev = 0.038 torso-normalized units; TrRot = 9.22°; LnFwr = 9.32°; composite AnyComp = maximum H01–H10 Z-score). Supervised comparators comprised Random Forest (RF), Gradient Boosted Decision Trees (GBDT), and Multilayer Perceptron (MLP) on a causal 32-dimensional biomechanical feature vector with fold-local StandardScaler, plus a lightweight causal ST-GCN-style network (adapted from Yan et al. [@yan2018]) on 21 core joints (omitting the 4 noisy distal fingertip landmarks) evaluated as skeleton-only (ST-GCN Only) and dual-stream (Biomech-STGCN), averaging 6 Monte Carlo dropout passes (MC = 6) at inference. Full hyperparameters and seeds (commit 721707c) are detailed in Additional file 1 (Supplementary Table S1; TRIPOD+AI Item 12). Always-Alarm and Never-Alarm trivial baselines (Deviation D5) were evaluated on identical patient streams.

## Patient-level threshold calibration and dose–response protocol (Deviation D9)

To test whether thresholds calibrated on a patient's own data, or on other stroke patients, improve detection, we ran a leakage-controlled calibration protocol locked in commit 8e330cd (*ANALYSIS_PLAN.md* v1.5) before writing or running calibration code.

**Deterministic within-patient split:** Because TRSP does not record chronological acquisition order, sequences for each stroke patient (P01–P09) were ordered deterministically in ascending alphabetical order of task condition label. The first sequence per patient formed the calibration set (CAL: 9 sequences, 4,731 frames; post-baseline $t \ge 30$ NoComp duration 5.6–23.8 s per patient; 4,115 post-baseline NoComp frames total), and all remaining sequences formed the held-out evaluation set (EVAL: 25 sequences, 16,204 frames, 491.1 s NoComp; zero sequence overlap with CAL; 4,731 + 16,204 = 20,935 frames). All strategies, including the healthy thresholds, were evaluated on this same EVAL set, which retained 5/5 positive patients (36/38 events) for TrRot, 3/3 positive patients (16/24 events) for ShElev, and 1 positive patient (P08, 4/11 events) for LnFwr.

**Pre-specified strategies (calibrated on the 3 causal single indicators ShElev, TrRot, and LnFwr; AnyComp not calibrated):**
- **C0 (Healthy locked control):** Locked healthy thresholds from commit 721707c (ShElev = 0.038, TrRot = 9.22°, LnFwr = 9.32°).
- **C1-free (primary; unfloored normal-segment quantile):** $\tau_{i,c} = Q_{95}(\mathrm{CAL}_{i,\mathrm{NoComp},t \ge 30})$, allowing patient thresholds to move either higher or lower than C0. Clinically, C1-free requires a therapist-confirmed normal-movement segment (operationalized as NoComp-labeled post-baseline frames) without requiring compensation-type labels. Quantile sensitivity evaluated $Q_{90}$ and $Q_{99}$.
- **C1-floor (Conservative-deployment sensitivity):** $\tau_{i,c} = \max(\tau^{\text{healthy}}_c, Q_{95}(\mathrm{CAL}_{i,\mathrm{NoComp},t \ge 30}))$ (plus $Q_{90}, Q_{99}$), designated a sensitivity analysis because the floor constrains alarm-time and detection changes directionally relative to C0.
- **C1-unlabeled (Zero-label sensitivity):** $\tau_{i,c} = Q_{95}(\mathrm{CAL}_{i,\mathrm{all},t \ge 30})$ over all post-baseline frames of CAL regardless of labels (plus $Q_{90}, Q_{99}$).
- **C2 (Labeled patient-specific Youden's *J*; case-level descriptive only):** Maximizes Youden's *J* on patient $i$'s CAL sequence only when CAL contains ≥1 positive event (≥10 frames): executable in only 1/5 patients for TrRot (P09), 2/3 for ShElev (P03, P08), and 0/1 for LnFwr; reported as individual case values without CIs or inference.
- **C3 (Cross-patient LOSO population threshold):** Maximizes Youden's *J* pooled across the other 8 patients' complete sequences (both their CAL and EVAL sequences, excluding target patient $i$), then applied to patient $i$'s EVAL set.

**Pre-specified secondary and sensitivity checks:** (1) Calibration-duration dose–response evaluating C1-free(Q95) and C1-unlabeled(Q95) on the leading 3 s (90 frames; 9/9 patients full), 5 s (150 frames; 9/9 full), 10 s (300 frames; 8/9 full), 15 s (450 frames; 4/9 full: P01, P05, P07, P08), and full post-baseline CAL (5.6–23.8 s), defined as the first $T \times 30$ post-baseline NoComp frames in frame order (not required to be contiguous; right-censored if shorter), accompanied by an uncensored subset sensitivity restricted to the 4 patients reaching ≥15 s with their matched subset C0 baseline; (2) pre-calibration indicator-specific Jump-Only artifact removal before computing Q95; and (3) threshold-only calibration (C0, C1-free, C1-floor, C1-unlabeled, C3; zero weight retraining) on frozen healthy-trained ST-GCN Only probabilities (descriptive only).

## Evaluation endpoints, secondary analyses, and statistical discipline

All clinical metrics were computed on stroke patient frames using contiguous positive events ≥10 frames (0.33 s; sensitivity ≥15 frames) and causal alarm debounce requiring ≥5 consecutive supra-threshold frames (0.17 s). Alarm-burden and operating metrics comprised frame-level ROC-AUC, PR-AUC, F1, Event Detection Rate (proportion of true events overlapped by ≥1 alarm frame), NoComp Alarm Time Proportion (NoComp Alarm%), False Alarms per Minute (FA/min), Pre-Active Event Proportion (PreActive%), Post-Onset Detection Latency (over newly triggered alarms only), median per-patient AUC, and a composite Operating Tradeoff Index ($\text{Event Detection Rate} - \text{NoComp Alarm proportion}$).

For Deviation D9, the pre-specified primary comparison was the paired difference C1-free(Q95) − C0 on TrRot evaluated jointly on three co-primary outcomes: ΔNoComp Alarm%, ΔEvent Detection Rate, and ΔFrame F1 (reported alongside ΔOperating Tradeoff Index). Inference used subject-clustered percentile Bootstrap (B = 1,000 resamples across 9 patients, seed 42), skipping empty-positive resamples via finite-value filtering (primary zero-shot effective positive resamples: ShElev 977/1,000 [exploratory], TrRot 1,000/1,000, AnyComp 1,000/1,000; LnFwr reported descriptively without CIs due to n = 2 full-cohort / n = 1 EVAL sparsity). Secondary TRSP analyses compared patient-only 9-fold LOSO against non-subject-disjoint stratified 5-fold random frame splits.

Five post hoc failure-mechanism analyses (described in detail in Additional file 1: Supplementary Table S2) examined: (1) amplitude distributions across healthy scripted (n = 10), stroke spontaneous (n = 2–5), and stroke NoComp (n = 9) frames; (2) full threshold–alarm-time sweeps; (3) indicator-specific tracking artifact removal (non-circular Jump-Only >0.15 shoulder-width units ±2 frames restricted to the joints entering each indicator, plus shoulder-only Jump + |ShElev_cal| > 0.25); (4) label-boundary timing offsets and ±0.5 s tolerance collars; and (5) a blinded clinical audit of 24 randomized three-view 3D stick-figure clips (12 longest NoComp false alarms + 12 labeled true positives; blinding and key custody by Y.S.) rated independently by two rehabilitation-physician co-authors (C.L., 2 years experience; J.C., 3 years) using an isolated local web app (*scripts/blinded_audit_webapp.py*), evaluated with Cohen's κ [@landis1977]. NTU subject-level medians (14 stroke vs. 12 healthy across 4 tasks) were compared via Cliff's δ [@cliff1993] (B = 2,000 Bootstrap 95% CI) and exact two-sided Mann–Whitney U tests with Holm–Bonferroni correction [@holm1979] across the 3 primary indicators.

## Software environment

All analyses ran in Python 3.13.9 using PyTorch 2.15.0, NumPy 2.1.3, SciPy 1.15.3, scikit-learn 1.6.1, pandas 2.2.3, Matplotlib 3.10.0, and protobuf 5.29.3 (exported verbatim into *outputs/tables/manuscript_verified_numbers.json*).

# Results

## Cohorts and event distribution

Participant selection flows across all three public cohorts are shown in Figure 1 and baseline characteristics in Table 1. Within TRSP stroke patients (P01–P09; 34 sequences, 20,935 frames), spontaneous compensations were sparse and task-dependent: shoulder elevation (24 events across P02, P03, P08) and trunk forward lean (11 events across P05, P08) occurred predominantly during forward reaching, whereas axial trunk rotation (38 events across P02, P04, P05, P08, P09) occurred during side-to-side reaching; three patients (P01, P06, P07) had zero annotated compensation frames.

![](jner_upload_package/figures/Figure1.png)

%% Image Caption **Figure 1.** STARD 2015 participant and data selection flow across the three public rehabilitation cohorts. Summarizes raw archives, exact exclusions (TRSP duplicate *robot/data_new/* tree; IRDS interrupted Subject 217 [61 trials] and ambiguous CorrectLabel = 3 [12 trials] from 30 raw subject IDs; NTU zero-tilt capture systems and 96 *mixAbnormal/* simulated-anomaly sessions from 12 healthy controls), and final analyzed cohorts including TRSP D9 calibration (9 sequences, 4,731 frames) and held-out evaluation (25 sequences, 16,204 frames) partitions.

## Healthy-tuned zero-shot transfer on TRSP stroke patients (control)

Zero-shot transfer from healthy controls (H01–H10) to all 9 TRSP stroke patients (20,935 frames) failed clinically across every detector family (Table 2, Figure 2). Frame-level F1 remained 0.000–0.278 and NoComp alarm time spanned 2.6%–47.9% (2.92–18.56 FA/min). Uncalibrated LnFwr achieved 100% event detection (11/11, n = 2 descriptive) only because alarms remained continuously active across 47.9% of NoComp time (PreActive = 100.0%, F1 = 0.054). Causal 1.0 s personal baseline calibration improved ShElev AUC (+0.143 [95% CI +0.009 to +0.297]; 0.552 → 0.695) and reduced NoComp alarm time (−23.2% [−40.6% to −9.8%]; 37.9% → 14.6%), left TrRot AUC essentially unchanged (0.727 → 0.737; detection 0.474 → 0.579; NoComp 11.7% → 14.6%), and reduced LnFwr NoComp alarm time (47.9% → 13.7%) while dropping event detection to 0/11 (F1 = 0.000; full paired deltas in Additional file 1: Supplementary Table S2).

Supervised tabular models (RF, GBDT, MLP) achieved 0.553–0.680 AUC on ShElev, 0.733–0.744 on TrRot, and 0.211–0.438 on LnFwr (0/11 events). Deep sequence models reached higher ranking AUC on TrRot (ST-GCN Only 0.802 [0.633–0.885]; Biomech-STGCN 0.851 [0.725–0.934]) yet still incurred F1 ≤ 0.251, 6.03–7.07 FA/min, and 0.000 ShElev detection. ST-GCN Only on LnFwr combined 0.818 event detection (9/11; AUC 0.955) with 5.2% NoComp alarm time, but rested on 2 positive patients (11 events), yielded F1 = 0.228, and detected zero ShElev events (Figure 2B).

%% Table Caption **Table 2.** Primary TRSP zero-shot performance on all 9 stroke patients (P01–P09; 34 sequences, 20,935 frames; trained/tuned exclusively on H01–H10).

| Method | Class (*n* pts / ≥10f ev) | Frame AUC (95% CI) | Med. Pat. AUC‡ | Frame F1 (95% CI) | Event Det. ≥10f (95% CI) | PreActive%‡ | Post-Onset Lat. (s)‡ | FA/min (95% CI) | NoComp Alarm%‡ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: Always-Alarm‡* | ShElev / TrRot / LnFwr / AnyComp | 0.500 | 0.500 | 0.048 / 0.093 / 0.027 / 0.161 | 1.000 | 100.0% | — | 1.70 | 99.3% |
| *Ref: Never-Alarm‡* | All classes | 0.500 | 0.500 | 0.000 | 0.000 | — | — | 0.00 | 0.0% |
| Single (Uncalibrated) | ShElev (3/24)* | 0.552 (0.354–0.733) | 0.389 | 0.033 (0.000–0.071) | 0.375 (0.000–0.778) | 66.7% | 0.33 | 5.65 (3.73–8.11) | 37.9% |
| Single (Uncalibrated) | TrRot (5/38) | 0.727 (0.555–0.862) | 0.764 | 0.183 (0.000–0.291) | 0.474 (0.000–0.744) | 100.0% | — | 2.92 (1.12–5.44) | 11.7% |
| Single (Uncalibrated) | LnFwr (2/11)† | 0.808 (desc., n=2) | 0.726 | 0.054 (desc., n=2) | 1.000 (desc., n=2) | 100.0% | — | 4.43 (2.40–6.25) | 47.9% |
| Single (Uncalibrated) | AnyComp (6/73) | 0.617 (0.405–0.759) | 0.551 | 0.203 (0.045–0.346) | 0.616 (0.200–0.883) | 100.0% | — | 6.60 (3.56–9.35) | 38.9% |
| Single (Causal 30f Cal) | ShElev (3/24)* | 0.695 (0.520–0.908) | 0.689 | 0.088 (0.000–0.155) | 0.333 (0.000–0.889) | 75.0% | 0.05 | 5.18 (3.31–7.19) | 14.6% |
| Single (Causal 30f Cal) | TrRot (5/38) | 0.737 (0.542–0.893) | 0.582 | 0.208 (0.000–0.346) | 0.579 (0.000–0.800) | 95.5% | 0.07 | 5.47 (2.55–9.68) | 14.6% |
| Single (Causal 30f Cal) | LnFwr (2/11)† | 0.649 (desc., n=2) | 0.698 | 0.000 (desc., n=2) | 0.000 (desc., n=2) | — | — | 4.52 (1.15–7.79) | 13.7% |
| Single (Causal 30f Cal) | AnyComp (6/73) | 0.573 (0.349–0.722) | 0.476 | 0.165 (0.014–0.291) | 0.438 (0.077–0.699) | 87.5% | 0.15 | 7.82 (5.03–11.36) | 28.9% |
| RF (Causal Biomech) | ShElev / TrRot / LnFwr† / AnyComp | 0.680 / 0.744 / 0.211 / 0.574 | 0.500 / 0.739 / 0.142 / 0.571 | 0.100 / 0.180 / 0.000 / 0.171 | 0.333 / 0.684 / 0.000 / 0.397 | 62.5 / 88.5 / — / 79.3% | 0.30 / 0.30 / — / 0.08 | 4.99 / 12.63 / 3.20 / 7.73 | 8.3 / 20.6 / 12.4 / 20.4% |
| GBDT (Causal Biomech) | ShElev / TrRot / LnFwr† / AnyComp | 0.583 / 0.733 / 0.309 / 0.567 | 0.326 / 0.731 / 0.215 / 0.613 | 0.089 / 0.163 / 0.000 / 0.170 | 0.292 / 0.579 / 0.000 / 0.466 | 71.4 / 77.3 / — / 70.6% | 0.17 / 0.27 / — / 0.15 | 5.09 / 6.97 / 3.77 / 9.52 | 8.9 / 18.0 / 11.6 / 25.2% |
| MLP (Causal Biomech) | ShElev / TrRot / LnFwr† / AnyComp | 0.553 / 0.733 / 0.438 / 0.541 | 0.315 / 0.689 / 0.365 / 0.548 | 0.021 / 0.170 / 0.000 / 0.158 | 0.083 / 0.605 / 0.000 / 0.452 | 0.0 / 47.8 / — / 48.5% | 0.52 / 0.35 / — / 0.20 | 7.73 / 13.19 / 5.09 / 18.56 | 4.1 / 9.6 / 8.4 / 18.9% |
| ST-GCN Only | ShElev / TrRot / LnFwr† / AnyComp | 0.495 / 0.802 / 0.955 / 0.704 | 0.293 / 0.841 / 0.823 / 0.617 | 0.005 / 0.226 / 0.228 / 0.278 | 0.000 / 0.474 / 0.818 / 0.493 | — / 33.3 / 77.8 / 55.6% | — / 0.50 / 0.40 / 0.23 | 4.99 / 7.07 / 3.96 / 8.39 | 4.0 / 9.8 / 5.2 / 13.3% |
| Biomech-STGCN | ShElev / TrRot / LnFwr† / AnyComp | 0.564 / 0.851 / 0.786 / 0.689 | 0.405 / 0.938 / 0.689 / 0.738 | 0.000 / 0.251 / 0.035 / 0.191 | 0.000 / 0.632 / 0.091 / 0.370 | — / 37.5 / 0.0 / 29.6% | — / 0.30 / 0.03 / 0.37 | 3.77 / 6.03 / 3.39 / 6.97 | 3.5 / 7.3 / 2.6 / 10.3% |

%% Table Note Unmarked columns were locked in commit 721707c; columns marked ‡ were added under Deviation D5 (commit c010045). *ShElev CIs are exploratory (n = 3 positive patients; 977/1,000 effective bootstrap resamples). †LnFwr has 2 positive patients (P05, P08); reported descriptively without CIs.

![](jner_upload_package/figures/Figure2.png)

%% Image Caption **Figure 2.** Primary TRSP zero-shot transfer from healthy controls (H01–H10) to all 9 post-stroke patients (P01–P09; 20,935 frames). (A) Frame-level ROC-AUC with subject-clustered Bootstrap 95% confidence intervals (B = 1,000; effective positive resamples: ShElev 977/1,000 [exploratory, n = 3 patients, 24 events], TrRot 1,000/1,000 [n = 5, 38 events], AnyComp 1,000/1,000 [n = 6, 73 events]); CIs are omitted for LnFwr (n = 2 positive patients [P05, P08], 11 events; descriptive only). GBDT is omitted for visual clarity and reported fully in Table 2. (B) Clinical operating space plotting event detection rate (≥10 frames) against NoComp false-alarm time (%) alongside Always-Alarm and Never-Alarm trivial baselines. ST-GCN LnFwr (detection 0.818, NoComp alarm 5.2%, F1 0.228) is annotated as resting on n = 2 patients (11 events).

## Biomechanical mechanism: amplitude mismatch and baseline-posture overlap

Healthy scripted compensation frames (n = 10) exhibited systematically larger causal-baseline excursions than spontaneous patient compensations (Figure 3): ShElev median 0.07 (IQR 0.03–0.10) vs. 0.02 (0.00–0.07) torso-normalized units (ΔMed = +0.05); TrRot 14.81° (4.74–26.28) vs. 9.75° (4.14–18.66) (ΔMed = +5.06°); and LnFwr 20.41° (14.27–28.40) vs. 1.30° (0.43–5.44) (ΔMed = +19.11°; P05 +0.80° vs. P08 +8.00°). The upper whisker of patients' NoComp LnFwr frames reached ~15° (IQR −3.76° to +3.80°), exceeding the 9.32° healthy cutoff. Across single-indicator threshold sweeps (Additional file 1: Supplementary Figure S2), achieving ≥80% event detection required tolerating 38.6%–47.7% NoComp alarm time. Illustrative patient timelines (Additional file 1: Supplementary Figure S1) further showed that multi-planar lateral trunk lean (14.1° in P03) inverted single-axis vertical shoulder height (AUC 0.320).

![](jner_upload_package/figures/Figure3.png)

%% Image Caption **Figure 3.** Biomechanical amplitude comparison of causal-baseline-calibrated excursions across stroke NoComp (n = 9), stroke spontaneous compensation (ShElev n = 3, TrRot n = 5, LnFwr n = 2), and healthy scripted compensation (n = 10) frames. Boxes show frame-level interquartile ranges and medians (without outliers); overlaid dots show per-subject medians. Panel headers report Healthy − Patient median differences; dashed red lines mark locked healthy thresholds. LnFwr spontaneous frames derive solely from P05 (+0.80°) and P08 (+8.00°); patient NoComp upper whiskers reach ~15°, exceeding the 9.32° healthy threshold.

## Patient-level threshold calibration and calibration-duration dose–response (Deviation D9)

On the held-out TRSP evaluation set (25 sequences, 16,204 frames across all 9 patients), brief single-clip patient calibration did not improve the detection–alarm trade-off over healthy-locked thresholds (Figure 4, Table 3A). For the pre-specified primary comparison on TrRot (n = 5 positive patients, 36 EVAL events), unfloored patient normal-segment calibration (C1-free Q95) yielded NoComp alarm time 17.6% (95% CI 8.1%–29.4%), event detection 0.583 (0.000–1.000), Frame F1 0.219 (0.000–0.396), and Tradeoff Index 0.407 (−0.110 to 0.749), compared with healthy control C0 (13.7% [5.5%–25.6%], 0.611 [0.000–0.833], F1 0.252 [0.000–0.387], Tradeoff Index 0.474 [−0.053 to 0.691]). All four paired deltas (C1-free Q95 − C0) crossed zero with point estimates slightly worse than C0: ΔNoComp Alarm% = +3.9% (−12.0% to +16.8%), ΔEvent Detection = −0.028 (−0.245 to +0.243), ΔFrame F1 = −0.034 (−0.137 to +0.069), and ΔTradeoff Index = −0.067 (−0.273 to +0.143).

Alternative threshold strategies likewise failed to lift the operating curve (Figure 4, Table 3A; full sensitivity tables in Additional file 1: Supplementary Table S4). Conservative floored calibration (C1-floor Q95 = max(C0, Q95)) reduced TrRot NoComp alarm time from 13.7% to 7.9% (Δ −5.8% [−17.1% to 0.0%], FA/min 5.38 → 3.54), but traded away event detection (0.611 → 0.500, Δ −0.111) while leaving Frame F1 unchanged (0.252 → 0.247, Δ −0.005). Zero-label calibration (C1-unlabeled Q95) produced nearly identical metrics to C1-free Q95 across all classes (TrRot: 17.6% NoComp, 0.583 detection, F1 0.219). Cross-patient LOSO thresholds (C3, tuned on the other 8 patients' complete sequences) worsened TrRot F1 (0.175) and Tradeoff Index (Δ −0.108 [−0.245 to −0.021]), inflated ShElev NoComp alarm time to 46.0% (Δ +33.3% [+21.3% to +48.7%], F1 0.044), and drove LnFwr NoComp alarm time to 57.0% (F1 0.019). On ShElev (exploratory, n = 3 / 16 events), C1-free Q95 more than doubled NoComp alarm time (12.8% → 27.8%, Δ +15.0% [−3.4% to +31.7%]) while lowering detection (0.312 → 0.250) and F1 (0.082 → 0.033). On LnFwr (descriptive, n = 1 positive patient P08 / 4 events), median C1-free Q95 thresholds were very low (0.39°, IQR 0.12°–1.23°) because 7/9 calibration clips started slightly flexed and relaxed slightly backward during NoComp frames (pooled CAL NoComp median −0.91°, Q95 +3.02° vs. EVAL NoComp Q95 +22.46°; per-patient distribution verified in Additional file 1: Supplementary Table S4); although lowering the threshold recovered all 4/4 EVAL lean events in P08 (vs. 0/4 for C0), it drove cohort NoComp alarm time from 17.8% to 40.5% (Δ +22.7% [+14.0% to +34.5%], F1 0.026).

Per-patient TrRot breakdown (Table 3B) explains why C1-free Q95 showed no net cohort benefit: in patients with high baseline rotation variability during CAL, C1-free Q95 sharply reduced EVAL NoComp alarms (P05: 52.3% → 5.5%; P07: 21.2% → 6.1%; P08: 25.5% → 22.5% with 100% detection), whereas in patients whose single calibration clip was quiet, C1-free Q95 collapsed the threshold and tripled to quadrupled EVAL false alarms (P01: 11.5% → 40.4%, τ = 2.15°; P03: 8.7% → 33.5%, τ = 5.76°; P04: 6.5% → 30.3%, τ = 5.98°). P01's calibration clip (*Rch_Sd2Sd_Bck_L_1*) and evaluation clips were the same side-to-side reaching task (and P09 also calibrated on *Rch_Sd2Sd_Bck_L_1*, yielding 0% detection under C0, C1-free, and C2), so in these two patients single-clip instability occurred without any cross-task mismatch.

Across calibration durations from 3 s to the full post-baseline clip (5.6–23.8 s; Figure 5), lengthening calibration increased TrRot detection from 0.444 (3–5 s; 9/9 full) to 0.583 (15 s [4/9 full] and Full), mirrored in the uncensored 4-patient ≥15 s subset (0.316 → 0.579, remaining below the matched 4-patient C0 detection of 0.789), while NoComp alarm time stayed flat at 15.3%–18.5% and never improved below C0 (13.7%). Labeled patient-specific calibration (C2) could not be run for most patients because CAL contained zero positive events (executable only in 1/5 TrRot [P09], 2/3 ShElev [P03, P08], and 0/1 LnFwr; case values in Additional file 1: Supplementary Table S4). Pre-calibration Jump-Only artifact filtering changed NoComp alarm time by <0.4% and detection by 0.000 across all classes, and threshold-only calibration of frozen ST-GCN Only probabilities (descriptive, Additional file 1: Supplementary Table S4) lifted TrRot detection (0.500 → 0.889) only by pushing NoComp alarm time from 12.5% to 31.4% (F1 0.233 → 0.227) while leaving ShElev detection at 0.000.

%% Table Caption **Table 3A.** Patient-level threshold calibration strategies on the fixed held-out TRSP evaluation set (25 sequences, 16,204 frames, 9 patients; Deviation D9 locked in commit 8e330cd).

| Class (*n* pos / ev) | Strategy | Median Threshold [IQR] | Event Det. ≥10f (95% CI) | NoComp Alarm% (95% CI) | Frame F1 (95% CI) | Δ vs. C0: NoComp% / Det / F1 (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TrRot** (5 / 36, **Primary**) | C0 (Healthy Locked) | 9.22° [9.22–9.22] | 0.611 (0.000–0.833) | 13.7% (5.5%–25.6%) | 0.252 (0.000–0.387) | Reference |
| TrRot | **C1-free (Q95, Primary)** | 9.21° [5.76–11.01] | 0.583 (0.000–1.000) | 17.6% (8.1%–29.4%) | 0.219 (0.000–0.396) | **+3.9% (−12.0 to +16.8%) / −0.028 (−0.245 to +0.243) / −0.034 (−0.137 to +0.069)** |
| TrRot | C1-floor (Q95, Conserv.) | 9.22° [9.22–11.01] | 0.500 (0.000–0.800) | 7.9% (3.7%–13.6%) | 0.247 (0.000–0.399) | −5.8% (−17.1 to +0.0%) / −0.111 (−0.245 to 0.000) / −0.005 (−0.070 to +0.062) |
| TrRot | C1-unlabeled (Q95) | 9.21° [5.75–11.05] | 0.583 (0.000–1.000) | 17.6% (8.1%–29.4%) | 0.219 (0.000–0.395) | +3.9% (−11.9 to +16.7%) / −0.028 (−0.245 to +0.243) / −0.034 (−0.136 to +0.068) |
| TrRot | C3 (Cross-Patient LOSO) | 7.86° [7.83–8.00] | 0.528 (0.000–0.807) | 16.2% (5.9%–30.6%) | 0.175 (0.000–0.274) | +2.5% (−0.4 to +5.7%) / −0.083 (−0.243 to 0.000) / −0.077 (−0.210 to 0.000) |
| **ShElev** (3 / 16, Explor.) | C0 (Healthy Locked) | 0.038 [0.038–0.038] | 0.312 (0.000–0.833) | 12.8% (4.4%–23.7%) | 0.082 (0.000–0.157) | Reference |
| ShElev | C1-free (Q95) | 0.031 [0.010–0.055] | 0.250 (0.000–0.500) | 27.8% (11.4%–42.6%) | 0.033 (0.000–0.116) | +15.0% (−3.4 to +31.7%) / −0.062 (−0.333 to +0.167) / −0.050 (−0.087 to +0.032) |
| ShElev | C1-floor (Q95) | 0.038 [0.038–0.055] | 0.188 (0.000–0.500) | 9.6% (4.2%–17.4%) | 0.057 (0.000–0.142) | −3.1% (−9.7 to +0.0%) / −0.125 (−0.333 to 0.000) / −0.025 (−0.027 to 0.000) |
| ShElev | C3 (Cross-Patient LOSO) | 0.009 [−0.007–0.009] | 0.562 (0.250–1.000) | 46.0% (29.5%–64.0%) | 0.044 (0.002–0.097) | +33.3% (+21.3 to +48.7%) / +0.250 (+0.167 to +0.333) / −0.038 (−0.079 to +0.038) |
| **LnFwr** (1 / 4, Desc.) | C0 (Healthy Locked) | 9.32° [9.32–9.32] | 0.000 (desc., n=1) | 17.8% (2.6%–30.1%) | 0.000 (desc., n=1) | Reference |
| LnFwr | C1-free (Q95) | 0.39° [0.12–1.23] | 1.000 (desc., n=1) | 40.5% (25.2%–51.5%) | 0.026 (desc., n=1) | +22.7% (+14.0 to +34.5%) / +1.000 / +0.026 (desc., n=1) |
| LnFwr | C3 (Cross-Patient LOSO) | −1.51° [−1.54 to −1.50] | 1.000 (desc., n=1) | 57.0% (40.7%–69.3%) | 0.019 (desc., n=1) | +39.2% (+27.6 to +55.3%) / +1.000 / +0.019 (desc., n=1) |

%% Table Note Complete Q90/Q99 sensitivities, C1-unlabeled, C2 case values, Jump-Only pre-calibration artifact sensitivity, and frozen ST-GCN Only descriptive tables are reported in Additional file 1 (Supplementary Table S4).

![](jner_upload_package/figures/Figure4.png)

%% Image Caption **Figure 4.** Patient-level threshold calibration operating space on the fixed held-out TRSP evaluation set (25 sequences, 16,204 frames, 9 patients; Deviation D9 locked in commit 8e330cd). (A) Axial trunk rotation (primary: n = 5 positive patients, 36 EVAL events), with subject-clustered Bootstrap 95% CI error bars shown for C0 and C1-free (Q95) and the pre-specified paired-delta summary box. (B) Shoulder elevation (exploratory: n = 3 positive patients, 16 EVAL events). (C) Trunk forward lean (descriptive: n = 1 positive patient [P08], 4 EVAL events). Dashed blue segments connect the C1-free quantile sensitivity sweep (Q99 → Q95 → Q90). C1-unlabeled (Q95) overlaps C1-free (Q95) in panels A and B; C1-floor (Q95) coincides identically with C0 in panel C.

%% Table Caption **Table 3B.** Per-patient TrRot threshold shifts and held-out EVAL alarm divergence under single-clip calibration (C1-free Q95 vs. C0 and C3).

| Patient | CAL Clip (seq[0]) | Post-Baseline NoComp (s) | EVAL TrRot Events | C0 Threshold | C1-free Q95 Threshold | C0 → C1-free NoComp% | C0 → C1-free Det | C3 NoComp% / Det |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| P01 | *Rch_Sd2Sd_Bck_L_1* (same task) | 22.3 | 0 | 9.22° | 2.15° | 11.5% → **40.4%** | — | 13.1% / — |
| P02 | *Rch_Fwr_Bck_L* | 10.8 | 5 | 9.22° | 9.21° | 7.7% → 7.7% | 0.000 → 0.000 | 10.2% / 0.000 |
| P03 | *Rch_Fwr_Bck_L* | 13.4 | 0 | 9.22° | 5.76° | 8.7% → **33.5%** | — | 14.6% / — |
| P04 | *Rch_Fwr_Bck_L* | 12.4 | 10 | 9.22° | 5.98° | 6.5% → **30.3%** | 0.700 → 1.000 | 1.0% / 0.400 |
| P05 | *Rch_Fwr_Bck_L* | 15.7 | 14 | 9.22° | 24.90° | 52.3% → **5.5%** | 0.714 → 0.429 | 61.1% / 0.714 |
| P06 | *Rch_Fwr_Bck_L* | 13.9 | 0 | 9.22° | 5.59° | 0.4% → 2.2% | — | 0.5% / — |
| P07 | *Rch_Fwr_Bck_L* | 23.8 | 0 | 9.22° | 30.06° | 21.2% → **6.1%** | — | 27.8% / — |
| P08 | *Rch_Fwr_Bck_L_1* | 19.3 | 5 | 9.22° | 11.01° | 25.5% → **22.5%** | 1.000 → 1.000 | 31.3% / 1.000 |
| P09 | *Rch_Sd2Sd_Bck_L_1* (same task) | 5.6 | 2 | 9.22° | 4.65° | 0.0% → 0.0% | 0.000 → 0.000 | 0.0% / 0.000 |

%% Table Note C1-free Q95 reduced false alarms in high-variability patients (P05, P07, P08) and increased them in quiet-CAL patients (P01, P03, P04, including same-task P01), so the effects cancelled at cohort level.

![](jner_upload_package/figures/Figure5.png)

%% Image Caption **Figure 5.** Calibration-duration dose–response curves across 3 s, 5 s, 10 s, 15 s, and full post-baseline calibration (seq[0]: 5.6–23.8 s NoComp) on the fixed held-out TRSP evaluation set. (A) Axial trunk rotation (primary: all 9 patients, 5 positive / 36 EVAL events). (B) Shoulder elevation (exploratory: all 9 patients, 3 positive / 16 EVAL events). Top panels show NoComp false-alarm time (%); bottom panels show event detection rate (≥10 frames). Shaded blue bands denote subject-clustered Bootstrap 95% CIs exclusively for all-9-patient C1-free (Q95). X-axis ticks report the number of patients reaching full post-baseline duration at each dose (9/9, 9/9, 8/9, 4/9, and full clip range 5.6–23.8 s). Green dotted curves show the pre-specified uncensored ≥15 s subset (n = 4: P01, P05, P07, P08; TrRot positive: P05, P08 [19 events]; ShElev positive: P08 only [6 events]) plotted alongside its own matched 4-patient C0 healthy reference line (green dash-dot; TrRot: 25.0% NoComp, 0.789 detection; ShElev: 21.9% NoComp, 0.833 detection), distinct from the all-9-patient C0 reference line (orange dash-dot).

## Decomposing apparent false alarms: artifacts, label boundaries, and blinded audit

Post hoc decomposition showed that hardware artifacts and label boundaries explained only a fraction of apparent NoComp false alarms (Additional file 1: Supplementary Table S2, Supplementary Figure S4). The non-circular indicator-specific Jump-Only filter (1.66% of shoulder frames; 8.40% of spine frames) left AUCs virtually unchanged and altered NoComp alarm time by −0.5 to +0.3 percentage points (ShElev 14.6% → 14.3%, TrRot 14.6% → 14.1%, LnFwr 13.7% → 14.0%); adding sustained shoulder-lock filtering (e.g., P08 after 7.6 s; 5.27% of frames, ~24% of shoulder NoComp alarms) still left residual NoComp alarm time above 11% (ShElev 11.5%, TrRot 11.4%). Although TrRot alarms preceded annotated onsets by a median −0.32 s and outlasted offsets by +0.47 s, a ±0.5 s tolerance collar shifted NoComp alarm time by only −1.7 to +0.2 percentage points (TrRot 14.6% → 12.9%, ShElev 14.6% → 14.1%, LnFwr 13.7% → 13.9%). An exploratory scapula-free midline spine proxy (SpineBase → SpineShoulder) performed poorly (AUC 0.561 [0.426–0.668], 51.3% NoComp alarm time).

In the blinded clinical audit of 24 randomized stick-figure clips rated independently by C.L. and J.C., inter-rater agreement was moderate (binary κ = 0.510, 4-class κ = 0.531; n = 23 excluding dual-flagged ungradable jump-artifact clip CLIP_004: κ = 0.493 / 0.504). All 4/4 sampled LnFwr false alarms (P01, P06) were unanimously rated NoComp; 4/12 (33.3%; 3/11 = 27.3% excluding CLIP_004; 2/6 = 33.3% among artifact-free clips) longest false alarms were unanimously rated compensatory (all 3 gradable consensus clips matched the algorithm's alarm class), whereas only 6/12 (50.0%) dataset-labeled true positives were unanimously confirmed and only 1/12 matched the original TRSP class label (Additional file 1: Supplementary Table S2).

## Data-leakage audit

Under patient-only 9-fold LOSO cross-validation on TRSP (Table 4), pooled AUCs remained low (0.108–0.638), even where median per-patient TrRot AUC reached 0.738–0.792 due to inter-patient score shifts. Non-subject-disjoint random 5-fold frame splits inflated pooled patient AUC to 0.962–0.998 (+0.35 to +0.89 AUC). Confirmatory internal IRDS auditing showed the same pattern (+0.136 to +0.221 AUC; Additional file 1: Supplementary Table S3).

%% Table Caption **Table 4.** Secondary TRSP patient-only 9-fold LOSO cross-validation versus non-subject-disjoint leaked random-frame splits.

| Model | Classes (ShElev / TrRot / LnFwr† / AnyComp) | LOSO Pooled AUC | LOSO Med. Pat. AUC‡ | Leaked Random Pooled AUC |
| :--- | :--- | :---: | :---: | :---: |
| RF (Causal Biomech) | ShElev / TrRot / LnFwr† / AnyComp | 0.476 / 0.571 / 0.108 / 0.391 | 0.490 / 0.738 / 0.358 / 0.464 | 0.989 / 0.988 / 0.998 / 0.978 |
| GBDT (Causal Biomech) | ShElev / TrRot / LnFwr† / AnyComp | 0.416 / 0.560 / 0.110 / 0.438 | 0.448 / 0.661 / 0.560 / 0.430 | 0.978 / 0.982 / 0.993 / 0.967 |
| MLP (Causal Biomech) | ShElev / TrRot / LnFwr† / AnyComp | 0.465 / 0.638 / 0.277 / 0.505 | 0.361 / 0.792 / 0.314 / 0.492 | 0.973 / 0.984 / 0.978 / 0.962 |

%% Table Note †LnFwr has 2 positive patients (P05, P08). ‡Added under Deviation D5.

## External cohort corroboration (NTU and IRDS)

On NTU *02Kinect+IMU* (14 stroke vs. 12 healthy *pureNormal*; Additional file 1: Supplementary Figure S3 and Supplementary Table S3), stroke survivors had larger subject-median 95th-percentile causal-baseline excursions in axial trunk rotation (10.78° [IQR 8.97–13.80] vs. 7.36° [6.36–9.52]; Cliff's δ = +0.679 [+0.321 to +0.929], Holm *p* = 0.0111) and trunk forward lean (7.42° [6.25–8.88] vs. 5.40° [5.20–5.88]; δ = +0.583 [+0.190 to +0.905], Holm *p* = 0.0252), whereas affected shoulder elevation was non-significant (22.27° vs. 17.31°; δ = +0.345 [−0.107 to +0.750], Holm *p* = 0.1427). The NTU stroke median 95th-percentile forward-lean excursion (7.42°) also falls below the healthy-simulated LnFwr cutoff (9.32°). The groups differ in age (44–86 vs. 25–59 years) and task execution, so the group differences cannot be attributed to stroke alone. On IRDS (15 mixed neuro/orthopedic patients, only 5 stroke; 1,110 trials), locked TRSP indicators showed no significant within-patient association with generic movement error after Holm correction (minimum Holm *p* = 0.3832; Additional file 1: Supplementary Table S3).

# Discussion

## Principal finding: threshold calibration did not rescue single-view detection

Zhi et al. showed that healthy-trained compensation detectors perform poorly on stroke patients [@zhi2018]. Our locked calibration evaluation (Deviation D9) extends that finding: in these 9 patients, neither brief single-clip within-session patient calibration nor cross-patient population thresholds produced clinically usable detection. On axial trunk rotation, unfloored normal-segment calibration (C1-free Q95) did not reduce false-alarm time (Δ +3.9%) or improve event detection (Δ −0.028) or Frame F1 (Δ −0.034). Conservative floored calibration (C1-floor Q95) lowered NoComp alarm time to 7.9% at the cost of event detection (0.611 → 0.500; F1 0.247), and cross-patient thresholds (C3) lowered TrRot F1 (0.175) and raised ShElev and LnFwr NoComp alarm time to 46.0%–57.0%. Threshold-only calibration of frozen ST-GCN Only probabilities moved along the same unfavorable trade-off curve (TrRot F1 0.233 → 0.227; ShElev detection 0.000). For the single biomechanical indicators, the limiting factor appeared to be modest intrinsic discrimination (median per-patient TrRot AUC 0.58–0.76), not threshold placement. The frozen ST-GCN had higher median per-patient TrRot AUC (0.84), yet single-clip recalibration still did not turn within-patient ranking into a better operating trade-off, which suggests that patient-specific score scaling cannot be estimated reliably from one short clip.

## Why brief single-clip calibration failed

Two mechanisms can explain this failure. First, healthy volunteers asked to simulate pathology exaggerate compensation amplitudes (+19.11° forward lean, +5.06° axial rotation, +0.05 torso units shoulder elevation), whereas patients' spontaneous compensations overlap heavily with their own non-compensatory seated posture shifts (Figure 3). Second, the per-patient breakdown (Table 3B) shows single-clip threshold instability. When a patient's brief calibration clip (5.6–23.8 s) was quieter than later reaching movements, unfloored Q95 collapsed the threshold and false alarms rose sharply (P01, P03, and P04 on TrRot; on LnFwr, 7/9 patients whose first clip started slightly flexed and relaxed backward, giving a median Q95 of 0.39°). P01 calibrated and was tested on the same side-to-side reaching task, and P09 also calibrated on side-to-side reaching; in these two cases, single-clip quantiles were unstable without cross-task mismatch. High-variability patients (P05, P07) instead saw large false-alarm reductions, and these patient-level gains and losses cancelled at cohort level.

## Clinical deployment implications

The calibration and sparsity results point to three lessons for deployment. First, labeled patient-specific calibration (C2) is rarely executable: during a short intake recording, most patients did not show the target compensation class (only 1/5 TrRot, 2/3 ShElev, and 0/1 LnFwr patients had calibration positives), so calibration schemes should not depend on capturing labeled compensations at intake. Second, brief single-clip normal-segment calibration is insufficient. Individualized systems may need multi-task, multi-repetition calibration or online clinician-in-the-loop adaptation over repeated therapy sessions; both are hypotheses for prospective testing. Third, threshold adjustment only moves along a weak operating curve, and single-view seated Kinect skeletons confound scapular protraction with axial thoracic rotation and miss multi-planar synergies (for example, lateral trunk lean inverting P03's vertical shoulder height). Clinical gains are therefore more likely to come from more discriminative sensing or representations, such as a sternal inertial sensor, synchronized RGB video, or multi-planar kinematic features.

## Evaluation methodology: why alarm burden must accompany AUC

Figure 2 shows that frame-level ROC-AUC up to 0.85 coexisted with Frame F1 ≤ 0.25 and a high real-time alarm burden once detectors ran with causal debounce. Uncalibrated LnFwr reached 100% event detection only by staying active across 47.9% of NoComp time (PreActive 100%). Reporting Event Detection Rate together with NoComp Alarm Time%, PreActive%, Post-Onset Latency, and Frame F1 exposes continuous-alarm artifacts and distinguishes a better operating curve from a shift along the same curve.

## Positioning within recent benchmarks and external cohorts

Our findings agree with Zhi et al. [@zhi2018] on TRSP and with Unger et al. [@unger2025] on webcam keypoint models (near 50% cross-subject accuracy against optical motion capture), and we quantify the +0.35 to +0.89 AUC inflation caused by random frame splitting [@saeb2017; @kapoor2023]. Recent post-stroke video corpora (Cóias et al. [@coias2025]), open clinical cohorts such as KIMORE [@capecci2019], and benchmarks such as Rehab-Pile [@ismailfawaz2025] and Zhu, Xiang, and Tian's IRDS leakage benchmark [@zhu2026] reflect the field's move toward subject-disjoint evaluation. In NTU, spontaneous post-stroke trunk-lean excursions (7.42° median 95th percentile) also fell below the healthy-simulated cutoff, subject to the age confound noted above. The null IRDS result reflects both its mixed cohort (5/15 stroke) and its generic movement-error label. Our blinded stick-figure audit (κ = 0.510/0.531; 50% confirmation and 1/12 class match on labeled TRSP true positives) points to two problems: stick-figure review without video is limited, and TRSP's original class annotations may be ambiguous during multi-planar reaching.

## Limitations

The study has eight limitations: (1) TRSP includes only 9 stroke patients with severe class sparsity (LnFwr n = 2 overall, n = 1 in D9 EVAL; ShElev n = 3), producing wide CIs; (2) D9 calibration and evaluation sequences came from the same recording session; cross-day sensor and posture drift in clinical use will likely be larger, so within-session results are optimistic; (3) sequences were ordered alphabetically by task label because TRSP lacks acquisition timestamps, and alphabetical order may not match chronological order; (4) for 7/9 patients CAL was forward reaching while TrRot occurred mainly in side-to-side reaching (cross-task calibration may underestimate same-task calibration, although P01 showed severe instability on the same task); (5) each patient had only one brief calibration sequence (<25 s total; 4/9 reached ≥15 s post-baseline NoComp); (6) Deviation D9 was conceived after inspecting primary zero-shot results, though its full protocol and label audit were locked in commit 8e330cd prior to writing or executing calibration code; (7) TRSP's original annotations lacked reported rater credentials, blinding, and reliability, and our blinded audit used video-free stick figures rated by two co-authors (2–3 years experience) rather than external raters; and (8) TRSP captures seated robotic reaching with Kinect v2, IRDS is predominantly non-stroke, and NTU comparisons are confounded by age mismatch (25–59 vs. 44–86 years).

# Conclusions

Neither healthy-simulated thresholds nor brief single-clip patient calibration yielded clinically usable detection of spontaneous post-stroke compensation in TRSP: across single biomechanical indicators, cross-patient thresholds, and frozen ST-GCN scoring, threshold adjustments moved along the same weak detection–alarm curve without improving Frame F1 or operating trade-off. Improving proximal compensation monitoring for clinical neurorehabilitation will require more discriminative sensing or multi-planar features, multi-task patient-grounded training data, and subject-disjoint evaluation reporting real-time alarm burden alongside AUC.

# Abbreviations

AnyComp: any compensation; AUC: area under the receiver operating characteristic curve; Biomech-STGCN: dual-stream biomechanical spatial temporal graph convolutional network; CAL: calibration set; CI: confidence interval; CMSA: Chedoke-McMaster Stroke Assessment; DL: deep learning; EVAL: held-out evaluation set; ExtVal: external validation; FA/min: false alarms per minute; FMA-UE: Fugl-Meyer Assessment of Upper Extremity; GBDT: gradient boosted decision trees; IMU: inertial measurement unit; IQR: interquartile range; IRB: institutional review board; IRDS: IntelliRehabDS; LnFwr: trunk forward lean; LOSO: leave-one-subject-out; MC: Monte Carlo; ML: machine learning; MLP: multilayer perceptron; NoComp: non-compensatory; NTU: Nanyang Technological University; PR-AUC: area under the precision–recall curve; Q90/Q95/Q99: 90th/95th/99th percentile; REB: Research Ethics Board; RF: random forest; RGB: red-green-blue; ROC: receiver operating characteristic; ROC-AUC: area under the receiver operating characteristic curve; SCI: spinal cord injury; SD: standard deviation; ShAsym: shoulder asymmetry; ShElev: shoulder elevation; STARD: Standards for Reporting of Diagnostic Accuracy Studies; ST-GCN: spatial temporal graph convolutional network; TBI: traumatic brain injury; TRIPOD+AI: Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis, updated for artificial intelligence; TrLat: lateral trunk lean; TrRot: axial trunk rotation; TRSP: Toronto Rehab Stroke Pose.

# Declarations

## Ethics approval and consent to participate

Not applicable. This study performed secondary analysis exclusively on three publicly available, fully de-identified datasets (TRSP, IntelliRehabDS, and NTU Repetitive Motion Capture), whose original data collections received institutional ethics approval (the Research Ethics Board at the Toronto Rehabilitation Institute – University Health Network [TRI-UHN] for TRSP [@zhi2018]; the Nanyang Technological University Institutional Review Board, IRB-2018-03-036, for NTU [@jatesiktat2022]) and participant written informed consent, as reported in the primary publications. No new human participant recruitment or clinical intervention was conducted, and institutional ethics review was therefore not required.

## Consent for publication

Not applicable.

## Availability of data and materials

All datasets are publicly accessible from their original providers: TRSP via GitHub (https://github.com/zhiderek/TRSPD) and Kaggle (https://www.kaggle.com/datasets/derekdb/toronto-robot-stroke-posture-dataset; license not specified in the GitHub repository; primary papers [@dolatabadi2017; @zhi2018]); IntelliRehabDS (IRDS) via Zenodo (https://doi.org/10.5281/zenodo.4610859; CC BY 4.0 license [@miron2021]); and NTU Repetitive Motion Capture via Zenodo (https://doi.org/10.5281/zenodo.6075092 [@jatesiktat2022]). All analysis code, verified metrics (*manuscript_verified_numbers.json* and *d9_\*.csv*), blinded audit tools, de-identified rating records, and the version-controlled analysis plan (*ANALYSIS_PLAN.md*, lock commits 721707c, c010045, and 8e330cd) are available on GitHub (https://github.com/sengyuxvc/stroke-compensation-transfer-eval) and archived on Zenodo (https://doi.org/10.5281/zenodo.24652024; all-versions concept DOI: https://doi.org/10.5281/zenodo.24644340).

## Competing interests

The authors declare that they have no competing interests.

## Funding

This work was supported by the Chongqing Joint Medical Research Project of the Science and Technology Bureau and Health Commission [grant number 2024QNXM048]. The funder had no role in the study design, data analysis, interpretation, or writing of the manuscript.

## Authors' contributions

Can Liu (C.L.): Conceptualization; clinical definition of proximal compensation indicators; blinded clinical rating (Rater 1); clinical interpretation; Writing – review & editing. Jinkui Cao (J.C.): Blinded clinical rating (Rater 2); verification of clinical rating criteria; Writing – review & editing. Yu Sheng (Y.S.): Methodology; Software; Formal analysis; Data curation; Visualization; preparation and blinding of audit clips; Supervision; Writing – original draft. All authors read and approved the final manuscript.

## Acknowledgements

Not applicable.

# Additional files

**Additional file 1 (.docx):** Supplementary Material containing Supplementary Figures S1–S4 (patient timelines, threshold–alarm sweeps, NTU known-groups excursions, and P08 tracking artifact), Supplementary Tables S1–S4 (ML/DL hyperparameters, baseline calibration deltas and post-hoc sensitivity/audit tables, full IRDS & NTU external validation tables, complete D9 calibration sensitivities including Q90/Q99, C1-unlabeled, C2 case values, pre-calibration Jump-Only sensitivity, frozen ST-GCN Only descriptive table, and per-patient LnFwr CAL vs. EVAL distribution audit), and Supplementary Note S1 (verbatim Git lock and timeline verification evidence).

**Additional file 2 (.docx):** Completed STARD 2015 diagnostic accuracy reporting checklist.

**Additional file 3 (.docx):** Completed TRIPOD+AI reporting checklist for supervised comparator models.

{{< pagebreak >}}

%% References Title References
