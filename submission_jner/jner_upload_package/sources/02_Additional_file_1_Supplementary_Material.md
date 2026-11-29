---
bibliography: ../../references.bib
csl: ../../biomed-central.csl
link-citations: true
---

%% Title Additional file 1: Supplementary Material

%% Author **Article title:** Brief patient-level threshold calibration did not rescue skeleton-based compensation detection after stroke: healthy-simulation transfer, single-clip calibration, and alarm burden\
**Authors:** Can Liu¹, Jinkui Cao², Yu Sheng³,⁴*\
**Journal:** *Journal of NeuroEngineering and Rehabilitation*

# Supplementary Figures

![](../figures/FigureS1.png){width=15.0cm}

%% Image Caption **Supplementary Figure S1.** Illustrative artifact-free stroke patient timelines comparing failure and success cases under causal 30-frame baseline-calibrated single indicators. (A) Failure case: P03 (Rch_Fwr_Bck_R; ShElev sequence AUC 0.320; concomitant lateral trunk lean 14.1°), where 4 of 5 labeled ShElev events remain near or below baseline and the lone alarm (14–15 s) is a false alarm. (B) Success case: P04 (Rch_Sd2Sd_Bck_L; TrRot patient AUC 0.947), where all 5 labeled rotation events exceed the 9.22° healthy threshold with ~0.3–0.5 s pre-onset and post-offset boundary spillover. Shaded grey region: causal 0–1 s baseline; colored shading: annotated events; red triangles: causal debounced alarms (≥5 frames).

![](../figures/FigureS2.png){width=15.5cm}

%% Image Caption **Supplementary Figure S2.** Post-hoc exploratory threshold sweeps mapping event detection rate (≥10 frames) against NoComp false-alarm time (%) on all 9 TRSP stroke patients (P01–P09; 20,935 frames). Solid blue curves: all patient frames; dashed green curves: indicator-specific artifact-removed sensitivity; red circles: locked healthy-tuned thresholds. Achieving ≥80% detection requires 38.6%–47.7% NoComp alarm time.

{{< pagebreak >}}

![](../figures/FigureS3.png){width=15.0cm}

%% Image Caption **Supplementary Figure S3.** Corroborating external cohort (NTU *02Kinect+IMU*, N = 26): subject-median 95th-percentile causal-baseline excursions across 4 repetitive tasks (COMB, RECT, POUR, TAP [file code TAB]). Boxes and dots show individual subject medians for healthy *pureNormal* controls (n = 12, age 25–59 years) and stroke survivors (n = 14, age 44–86 years), with Cliff's δ (95% CI), exact Mann–Whitney U *p*, and Holm-adjusted *p* across the 3 pre-specified primary indicators. Groups are not age-matched and may differ in movement speed; group differences cannot be attributed solely to stroke.

![](../figures/FigureS4.png){width=15.0cm}

%% Image Caption **Supplementary Figure S4.** Kinect left-shoulder tracking artifact in P08 (Rch_Fwr_Bck_L_2) and unaffected spine-only forward lean. Sustained ShoulderLeft jump/lock (>7.6 s, yellow shading) drives continuous false alarms in ShElev and TrRot, whereas spine-only LnFwr (using only SpineBase and SpineShoulder) remains smooth and tracks all 4 true lean peaks below the 9.32° healthy threshold, motivating indicator-specific artifact removal (Supplementary Table S2).

{{< pagebreak >}}

# Supplementary Tables

%% Table Caption **Supplementary Table S1.** Supervised ML/DL comparator hyperparameters, class-imbalance handling, and threshold selection (TRIPOD+AI Item 12; verified against locked commit 721707c).

| Model | Input Representation | Architecture / Hyperparameters | Imbalance Handling | Training & Seed | Binary Thresholding |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RF (Biomech) | 32-dim causal frame features + fold-local StandardScaler | 200 trees, max_depth = 8 | class_weight = balanced | Fit strictly on H01–H10; random_state = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| GBDT (Biomech) | 32-dim causal frame features + StandardScaler | 80 trees, max_depth = 3, lr = 0.08, subsample = 0.8 | Unweighted deviance loss | Fit strictly on H01–H10; random_state = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| MLP (Biomech) | 32-dim causal frame features + StandardScaler | Hidden layers (64, 32), L2 α = 0.01, max_iter = 600, early_stopping = True | Unweighted log-loss | Fit strictly on H01–H10; random_state = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| ST-GCN Only (Lightweight ST-GCN-style) | Causal trailing 15-frame (0.5 s) root-centered 21-joint clips (omits 4 distal finger tips) | GraphLinearBlock + 1D temporal pyramid | Inverse-frequency weighted CrossEntropyLoss | 12 epochs, batch 256, AdamW (lr = 1e-3, wd = 1e-2), CosineAnnealingLR, 6 MC-dropout passes averaged, seed = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| Biomech-STGCN (Lightweight Dual-Stream) | Dual-stream: 15-frame 21-joint clips + 8 instantaneous causal biomechanical features | Skeleton ST-GCN-style branch fused with biomechanical MLP branch | Inverse-frequency weighted CrossEntropyLoss | 12 epochs, batch 256, AdamW (lr = 1e-3, wd = 1e-2), CosineAnnealingLR, 6 MC-dropout passes averaged, seed = 42 | Youden's *J* on H01–H10 (120 quantiles) |

%% Table Caption **Supplementary Table S2.** Paired causal baseline calibration deltas on TRSP patients (34 sequences) and post-hoc sensitivity / blinded clinical audit summaries.

| Analysis & Stratum | Class / Scope | Metric Summary | Primary → Sensitivity / Delta Result |
| :--- | :--- | :--- | :--- |
| Paired Baseline Delta (Cal − Uncal) | ShElev (n=3, explor.) | ΔAUC / ΔDet / ΔNoComp% | +0.143 (+0.009 to +0.297) / −0.042 (−0.182 to +0.111) / −23.2% (−40.6% to −9.8%) |
| Paired Baseline Delta (Cal − Uncal) | TrRot (n=5) | ΔAUC / ΔDet / ΔNoComp% | +0.010 (−0.089 to +0.069) / +0.105 (0.000 to +0.222) / +2.9% (−5.4% to +10.2%) |
| Paired Baseline Delta (Cal − Uncal) | LnFwr (n=2, desc.) / AnyComp (n=6) | ΔAUC / ΔDet / ΔNoComp% | LnFwr: −0.159 / −1.000 / −34.2% (−62.0% to −10.6%); AnyComp: −0.044 / −0.178 / −10.1% |
| Artifact Removal (Jump-Only, Non-Circular) | ShElev / TrRot / LnFwr | Artifact frames: 1.66% / 1.66% / 8.40% | AUC: 0.695→0.697 / 0.737→0.740 / 0.649→0.649; NoComp%: 14.6→14.3% / 14.6→14.1% / 13.7→14.0% |
| Artifact Removal (Jump + ShLock) | ShElev (circular) / TrRot | Artifact frames: 5.27% (24.8% / 24.3% of NoComp alarms) | AUC: 0.695→0.676 / 0.737→0.764; NoComp%: 14.6→11.5% / 14.6→11.4% |
| Boundary Offset & ±0.5 s Collar | ShElev / TrRot / LnFwr | TrRot offset: −0.32 s onset, +0.47 s end (22/38 det) | NoComp%: 14.6→14.1% / 14.6→12.9% / 13.7→13.9% |
| Blinded Audit (All 24 / Gradable 23) | 12 FA + 12 TP clips (C.L., J.C.) | κ = 0.510 binary, 0.531 4-class (n=23: 0.493 / 0.504) | FA consensus comp: 4/12 (33.3%) [n=11: 3/11 (27.3%); artifact-free 2/6 (33.3%)]; TP consensus: 6/12 (50.0%; exact class 1/12) |

%% Table Caption **Supplementary Table S3A.** External cohorts summary: IRDS (15 patients, 1,110 trials, locked zero-shot) and NTU *02Kinect+IMU* (N = 26, threshold-free known-groups).

| Cohort & Indicator | Mode / Scope | Group Summary or Paired Diff. Med [IQR] | Effect Size / Patient AUC (95% CI) | Raw *p* | Holm *p* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| IRDS (n=15) ShElev_p95 | Uncal / Causal-15f (D1) | −0.019 / −0.008 (incorrect − correct) | AUC 0.486 (0.346–0.634) / 0.466 (0.378–0.549) | 0.1205 / 0.0479 | 0.7230 / 0.3832 |
| IRDS (n=15) TrRot_p95 | Uncal / Causal-15f (D1) | +1.618 / +0.839 | AUC 0.541 (0.441–0.625) / 0.510 (0.439–0.577) | 0.1688 / 0.2524 | 0.7230 / 0.7230 |
| IRDS (n=15) LnFwr_p95 | Uncal / Causal-15f (D1) | −0.115 / +0.331 | AUC 0.432 (0.302–0.600) / 0.578 (0.503–0.646) | 0.7615 / 0.1205 | 0.7615 / 0.7230 |
| IRDS (n=15) Locked_AnyComp_Z | Uncal / Causal-15f (D1) | −0.072 / −0.156 | AUC 0.485 (0.338–0.640) / 0.439 (0.369–0.513) | 0.1514 / 0.0479 | 0.7230 / 0.3832 |
| NTU (N=26) \|Δ trunkFrontalTilt\| (°) | 4 tasks (COMB/RECT/POUR/TAP) | Stroke 7.42 [6.25, 8.88] vs. Healthy 5.40 [5.20, 5.88] | Cliff's δ = +0.583 (+0.190 to +0.905) | 0.0126 | 0.0252 |
| NTU (N=26) \|Δ trunkOrientationY\| (°) | 4 tasks | Stroke 10.78 [8.97, 13.80] vs. Healthy 7.36 [6.36, 9.52] | Cliff's δ = +0.679 (+0.321 to +0.929) | 0.0037 | 0.0111 |
| NTU (N=26) \|Δ right preShoulderUp\| (°) | 4 tasks | Stroke 22.27 [17.76, 26.10] vs. Healthy 17.31 [13.52, 21.48] | Cliff's δ = +0.345 (−0.107 to +0.750) | 0.1427 | 0.1427 |

%% Table Note IRDS Holm *p* adjusts across 8 locked primary tests (minimum across all 12 tests = 0.5748). NTU Holm *p* adjusts across 3 pre-specified primary indicators.

%% Table Caption **Supplementary Table S3B.** IRDS patient-only internal cross-validation (15 patients, 1,110 trials) versus leaked random 5-fold splits (Deviation D3; acknowledging Zhu, Xiang, and Tian [@zhu2026]).

| Validation Protocol | Model | Patient ROC-AUC (95% CI) | Macro F1 | Incorrect-Trial Recall |
| :--- | :--- | :---: | :---: | :---: |
| 15-Fold LOSO (Subject-Disjoint) | RF / GBDT / MLP | 0.751 (0.658–0.825) / 0.720 (0.629–0.793) / 0.789 (0.721–0.867) | 0.694 / 0.654 / 0.720 | 0.603 / 0.547 / 0.642 |
| 5-Fold Group K-Fold (Subject-Disjoint) | RF / GBDT / MLP | 0.722 (0.631–0.793) / 0.725 (0.650–0.790) / 0.784 (0.722–0.852) | 0.675 / 0.658 / 0.704 | 0.529 / 0.537 / 0.588 |
| 5-Fold Group K-Fold (Subject-Disjoint) | ST-GCN Only / Biomech-STGCN | 0.736 (0.642–0.808) / 0.748 (0.671–0.814) | 0.640 / 0.675 | 0.479 / 0.582 |
| 5-Fold Random Split (Leaked) | RF / GBDT / MLP | 0.943 (0.907–0.963) / 0.919 (0.872–0.945) / 0.920 (0.868–0.950) | 0.883 / 0.863 / 0.848 | 0.825 / 0.805 / 0.792 |
| 5-Fold Random Split (Leaked) | ST-GCN Only / Biomech-STGCN | 0.893 (0.812–0.928) / 0.945 (0.906–0.961) | 0.839 / 0.879 | 0.763 / 0.827 |

{{< pagebreak >}}

%% Table Caption **Supplementary Table S4A.** Complete Deviation D9 sensitivity results: quantile sweeps (Q90/Q99), pre-calibration Jump-Only artifact removal, C2 case-level values, and frozen ST-GCN Only descriptive calibration on held-out EVAL (25 sequences, 16,204 frames).

| Analysis Block | Class | Strategy / Case | Event Det. ≥10f | NoComp Alarm% | Frame F1 | FA/min |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Quantile Sensitivity (Single Biomech) | TrRot | C1-free (Q90) / C1-free (Q99) / C1-floor (Q99) | 0.583 / 0.444 / 0.361 | 19.9% / 13.5% / 4.7% | 0.204 / 0.220 / 0.245 | 5.50 / 4.28 / 3.05 |
| Quantile Sensitivity (Single Biomech) | ShElev | C1-free (Q90) / C1-free (Q99) / C1-floor (Q99) | 0.312 / 0.188 / 0.188 | 33.2% / 22.9% / 9.5% | 0.032 / 0.029 / 0.057 | 10.63 / 9.04 / 4.89 |
| Quantile Sensitivity (Single Biomech) | LnFwr (n=1) | C1-free (Q90) / C1-free (Q99) / C1-unlabeled (Q95) | 1.000 / 0.500 / 1.000 | 45.1% / 37.0% / 39.7% | 0.023 / 0.017 / 0.026 | 12.34 / 10.75 / 12.58 |
| Pre-Calibration Jump-Only Filter | TrRot / ShElev / LnFwr | C1-free (Q95) [51 / 51 / 82 CAL jump frames excl.] | 0.583 / 0.250 / 1.000 | 17.7% / 27.8% / 40.6% | 0.218 / 0.033 / 0.026 | — |
| C2 Case-Level (Descriptive, No CIs) | ShElev | P03 (5 CAL → 6 EVAL ev; τ=0.0159) vs. C0 | 0.333 (C0: 0.000) | 30.0% (C0: 3.6%) | 0.100 (C0: 0.000) | — |
| C2 Case-Level (Descriptive, No CIs) | ShElev | P08 (3 CAL → 6 EVAL ev; τ=0.0606) vs. C0 | 0.667 (C0: 0.833) | 34.1% (C0: 39.8%) | 0.179 (C0: 0.200) | — |
| C2 Case-Level (Descriptive, No CIs) | TrRot | P09 (2 CAL → 2 EVAL ev; τ=4.87°) vs. C0 | 0.000 (C0: 0.000) | 0.0% (C0: 0.0%) | 0.000 (C0: 0.000) | — |
| Frozen ST-GCN Only (Descriptive) | TrRot | C0 / C1-free(Q95) / C1-floor(Q95) / C3 | 0.500 / 0.889 / 0.500 / 0.861 | 12.5% / 31.4% / 12.5% / 37.1% | 0.233 / 0.227 / 0.233 / 0.202 | 9.53 / 16.25 / 9.53 / 15.88 |
| Frozen ST-GCN Only (Descriptive) | ShElev | C0 / C1-free(Q95) / C1-floor(Q95) / C3 | 0.000 / 0.000 / 0.000 / 0.250 | 4.5% / 16.3% / 3.6% / 50.7% | 0.000 / 0.002 / 0.000 / 0.017 | 5.25 / 18.81 / 4.03 / 34.94 |
| Frozen ST-GCN Only (Descriptive) | LnFwr (n=1) | C0 / C1-free(Q95) / C1-floor(Q95) / C3 | 0.500 / 0.000 / 0.000 / 0.000 | 3.7% / 6.2% / 1.2% / 7.3% | 0.022 / 0.000 / 0.000 / 0.000 | 4.52 / 9.90 / 2.81 / 8.92 |

%% Table Caption **Supplementary Table S4B.** Per-patient LnFwr_cal verification (CAL post-baseline NoComp vs. EVAL NoComp) explaining the low median C1-free Q95 threshold (+0.39°).

| Patient | CAL Clip (seq[0]) | CAL NoComp Q50 / Q95 / Max (°) | EVAL NoComp Q50 / Q95 / Max (°) |
| :--- | :--- | :---: | :---: |
| P01 | *Rch_Sd2Sd_Bck_L_1* | +1.23 / +3.60 / +4.18 | +3.88 / +19.45 / +25.33 |
| P02 | *Rch_Fwr_Bck_L* | −1.18 / +0.39 / +0.75 | −5.10 / +3.42 / +7.63 |
| P03 | *Rch_Fwr_Bck_L* | +2.67 / +4.71 / +4.94 | +0.14 / +8.01 / +9.81 |
| P04 | *Rch_Fwr_Bck_L* | −1.31 / +0.12 / +0.45 | +0.12 / +9.00 / +16.40 |
| P05 | *Rch_Fwr_Bck_L* | −8.42 / −0.02 / +2.25 | +3.70 / +12.70 / +17.87 |
| P06 | *Rch_Fwr_Bck_L* | −1.79 / +0.29 / +0.96 | +4.81 / +28.34 / +31.92 |
| P07 | *Rch_Fwr_Bck_L* | −0.31 / +0.88 / +1.70 | +0.69 / +9.55 / +11.01 |
| P08 | *Rch_Fwr_Bck_L_1* | −5.06 / +0.05 / +7.55 | −4.66 / +3.54 / +8.32 |
| P09 | *Rch_Sd2Sd_Bck_L_1* | −1.07 / +1.23 / +1.87 | +0.01 / +0.55 / +0.91 |
| **Pooled** | **All 9 patients** | **IQR −3.78 to +0.63; Q50 −0.91; Q95 +3.02** | **IQR −3.83 to +6.25; Q50 +0.32; Q95 +22.46** |

%% Table Note Across all 34 sequences combined, pooled NoComp LnFwr_cal IQR is −3.76° to +3.80° (Q95 +19.36°), matching the main amplitude distribution identically. In 7/9 patients, seq[0] began slightly flexed and relaxed slightly backward during NoComp frames, yielding low CAL Q95 values (median +0.39°), whereas subsequent EVAL sequences drifted forward.

%% Table Caption **Supplementary Table S5A.** Deviation D10 same-task single-clip calibration eligibility across all 9 TRSP stroke patients (written to *d10_eligibility.csv* prior to running calibration; locked in commit 43b883b).

| Patient | Task Family | Eligible (≥2 seqs) | CAL Sequence | EVAL Sequences | CAL Post-Baseline NoComp (s) | EVAL Events (TrRot / ShElev / LnFwr) |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: |
| P01 | Sd2Sd | Yes (4) | *Rch_Sd2Sd_Bck_L_1* | *L_2; R_1; R_2* | 22.27 | 0 / 0 / 0 |
| P02 | Sd2Sd | Yes (2) | *Rch_Sd2Sd_Bck_L* | *Rch_Sd2Sd_Bck_R* | 15.73 | 5 / 0 / 0 |
| P03 | Sd2Sd | Yes (2) | *Rch_Sd2Sd_Bck_L* | *Rch_Sd2Sd_Bck_R* | 16.20 | 0 / 0 / 0 |
| P04 | Sd2Sd | Yes (2) | *Rch_Sd2Sd_Bck_L* | *Rch_Sd2Sd_Bck_R* | 19.50 | 5 / 0 / 0 |
| P05 | Sd2Sd | Yes (3) | *Rch_Sd2Sd_Bck_L_1* | *L_2; R_2* | 12.50 | 9 / 0 / 0 |
| P06 | Sd2Sd | Yes (2) | *Rch_Sd2Sd_Bck_L* | *Rch_Sd2Sd_Bck_R* | 18.93 | 0 / 0 / 0 |
| P07 | Sd2Sd | No (1) | — | — | — | — |
| P08 | Sd2Sd | No (1) | — | — | — | — |
| P09 | Sd2Sd | Yes (2) | *Rch_Sd2Sd_Bck_L_1* | *Rch_Sd2Sd_Bck_L_2* | 5.60 | 2 / 0 / 0 |
| P01 | Fwr | No (0) | — | — | — | — |
| P02 | Fwr | Yes (2) | *Rch_Fwr_Bck_L* | *Rch_Fwr_Bck_R* | 10.80 | 0 / 4 / 0 |
| P03 | Fwr | Yes (2) | *Rch_Fwr_Bck_L* | *Rch_Fwr_Bck_R* | 13.37 | 0 / 6 / 0 |
| P04 | Fwr | Yes (2) | *Rch_Fwr_Bck_L* | *Rch_Fwr_Bck_R* | 12.43 | 0 / 0 / 0 |
| P05 | Fwr | No (1) | — | — | — | — |
| P06 | Fwr | Yes (3) | *Rch_Fwr_Bck_L* | *R; R_2* | 13.90 | 0 / 0 / 0 |
| P07 | Fwr | Yes (2) | *Rch_Fwr_Bck_L* | *Rch_Fwr_Bck_R_1* | 23.77 | 0 / 0 / 0 |
| P08 | Fwr | Yes (3) | *Rch_Fwr_Bck_L_1* | *L_2; R* | 19.33 | 0 / 6 / 4 |
| P09 | Fwr | No (0) | — | — | — | — |

%% Table Caption **Supplementary Table S5B.** Deviation D10 same-task single-clip calibration results (per-patient and pooled; strictly descriptive without Bootstrap CIs because fewer than 5 eligible patients had EVAL events per indicator).

| Analysis & Indicator | Patient / Pool (EVAL ev) | Threshold (C0 / C1-free / C1-floor) | NoComp Alarm% (C0 / C1-free / C1-floor) | FA/min (C0 / C1-free / C1-floor) | Event Det. ≥10f (C0 / C1-free / C1-floor) | Frame F1 (C0 / C1-free / C1-floor) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| D10-Sd2Sd: TrRot | P01 (0) | 9.22° / 2.15° / 9.22° | 11.5% / 40.4% / 11.5% | 4.20 / 4.20 / 4.20 | — | — |
| D10-Sd2Sd: TrRot | P02 (5) | 9.22° / 5.68° / 9.22° | 0.0% / 0.0% / 0.0% | 0.00 / 0.00 / 0.00 | 0.000 / 0.000 / 0.000 | 0.000 / 0.016 / 0.000 |
| D10-Sd2Sd: TrRot | P03 (0) | 9.22° / 10.99° / 10.99° | 2.8% / 2.8% / 2.8% | 3.94 / 3.94 / 3.94 | — | — |
| D10-Sd2Sd: TrRot | P04 (5) | 9.22° / 17.01° / 17.01° | 0.7% / 0.0% / 0.0% | 0.00 / 0.00 / 0.00 | 0.400 / 0.000 / 0.000 | 0.469 / 0.000 / 0.000 |
| D10-Sd2Sd: TrRot | P05 (9) | 9.22° / 23.25° / 23.25° | 52.6% / 13.8% / 13.8% | 17.54 / 6.58 / 6.58 | 0.556 / 0.444 / 0.444 | 0.234 / 0.315 / 0.315 |
| D10-Sd2Sd: TrRot | P06 (0) | 9.22° / 4.76° / 9.22° | 0.0% / 0.0% / 0.0% | 0.00 / 0.00 / 0.00 | — | — |
| D10-Sd2Sd: TrRot | P09 (2) | 9.22° / 4.65° / 9.22° | 0.0% / 0.0% / 0.0% | 0.00 / 0.00 / 0.00 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| **D10-Sd2Sd: TrRot** | **Pooled (7 elig, 4 pos / 21 ev)** | **9.22° / 5.68° / 9.22°** | **12.3% / 17.6% / 6.6%** | **4.47 / 2.87 / 2.87** | **0.333 / 0.190 / 0.190** | **0.213 / 0.083 / 0.127** |
| D10-Fwr: ShElev | P02 (4) | 0.038 / 0.042 / 0.042 | 0.0% / 0.0% / 0.0% | 0.00 / 0.00 / 0.00 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| D10-Fwr: ShElev | P03 (6) | 0.038 / 0.031 / 0.038 | 8.7% / 10.4% / 8.7% | 5.20 / 5.20 / 5.20 | 0.000 / 0.167 / 0.000 | 0.000 / 0.185 / 0.000 |
| D10-Fwr: ShElev | P04 (0) | 0.038 / 0.001 / 0.038 | 0.0% / 83.2% / 0.0% | 0.00 / 22.50 / 0.00 | — | — |
| D10-Fwr: ShElev | P06 (0) | 0.038 / 0.010 / 0.038 | 5.6% / 23.1% / 5.6% | 4.36 / 18.55 / 4.36 | — | — |
| D10-Fwr: ShElev | P07 (0) | 0.038 / 0.282 / 0.282 | 0.0% / 0.0% / 0.0% | 0.00 / 0.00 / 0.00 | — | — |
| D10-Fwr: ShElev | P08 (6) | 0.038 / 0.214 / 0.214 | 48.4% / 26.1% / 26.1% | 9.49 / 1.58 / 1.58 | 0.833 / 0.500 / 0.500 | 0.258 / 0.218 / 0.218 |
| **D10-Fwr: ShElev** | **Pooled (6 elig, 3 pos / 16 ev)** | **0.038 / 0.037 / 0.040** | **14.3% / 27.9% / 8.9%** | **4.20 / 10.70 / 2.29** | **0.312 / 0.250 / 0.188** | **0.180 / 0.086 / 0.131** |
| **D10-Fwr: LnFwr** | **Pooled (6 elig, 1 pos [P08] / 4 ev)** | **9.32° / 0.34° / 9.32°** | **11.1% / 29.2% / 11.1%** | **5.35 / 14.90 / 5.35** | **0.000 / 1.000 / 0.000** | **0.000 / 0.104 / 0.000** |

%% Table Note Pre-specified D10 interpretation rule: 0/4 eligible positive TrRot patients reduced EVAL NoComp alarm time under C1-free Q95 without reducing event detection, so the D9 null result also held under task-matched calibration in the eligible patients. Pooled paired deltas (C1-free − C0 / C1-floor − C0): TrRot ΔNoComp +5.3% / −5.7%, ΔDet −0.143 / −0.143, ΔF1 −0.130 / −0.086; ShElev ΔNoComp +13.6% / −5.4%, ΔDet −0.062 / −0.125, ΔF1 −0.094 / −0.049; LnFwr ΔNoComp +18.0% / 0.0%, ΔDet +1.000 / 0.000, ΔF1 +0.104 / 0.000. Full per-patient LnFwr values are archived in *outputs/tables/d10_same_task_per_patient.csv*.

# Supplementary Note S1: Version-Controlled Lock & Git Timeline Evidence

To support transparent auditing of chronological locking prior to Deviation D9 and Deviation D10 execution, the following verbatim Git history records are preserved in the public repository:

- **v1.0 Pre-IRDS Lock**: 721707c32861413b937cb464a0d5de683172283c (721707c, 2026-11-28) — locked biomechanical indicators, healthy-only TRSP thresholds, and primary metrics before IRDS evaluation.
- **v1.1 Pre-NTU & D5 Lock**: c010045865730b219350b512fa1a6e601e84d663 (c010045, 2026-11-28) — locked NTU 02Kinect+IMU known-groups protocol and Deviation D5 diagnostic metrics before NTU evaluation.
- **v1.5 Pre-D9 Lock**: 8e330cdd18d88cb2e04a6149370c45f1def15b92 (8e330cd, 2026-11-29 19:57:30 +08:00) — locked *ANALYSIS_PLAN.md* v1.5 (Deviation D9 protocol and pre-execution label-only TRSP audit table) before creating or executing D9 calibration code.
- **First Commit Creating D9 Calibration Code & Results (*git log --follow scripts/run_d9_patient_calibration.py*)**: 77abcf1e14227d80a5ac1de7c617a6e4c3ab9e41 (77abcf1, 2026-11-29 20:08:14 +08:00) — post-dates lock commit 8e330cd.
- **v1.6 Pre-D10 Lock**: 43b883b94fd83c712b64ff66eb9e14452af5040f (43b883b, 2026-11-29 21:25:55 +08:00) — append-only addition of Deviation D10 (same-task single-clip calibration sensitivity; 41 insertions, 0 deletions to D9) before creating or executing D10 code.
- **First Commit Creating D10 Calibration Code & Results (*git log --follow scripts/run_d10_same_task_calibration.py*)**: 90c7d5cbc7aaa9782506560bb19f727a90d3889a (90c7d5c, 2026-11-29 21:28:31 +08:00) — post-dates lock commit 43b883b.
- **Plan Integrity After Lock (*git diff 43b883b HEAD -- ANALYSIS_PLAN.md*)**: Empty diff (zero post-lock edits to *ANALYSIS_PLAN.md*).

%% References Title Reference
