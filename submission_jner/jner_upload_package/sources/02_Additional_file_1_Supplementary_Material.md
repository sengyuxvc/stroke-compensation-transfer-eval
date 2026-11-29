---
bibliography: ../../references.bib
csl: ../../biomed-central.csl
link-citations: true
---

%% Title Additional file 1: Supplementary Material

%% Author **Article title:** Detectors tuned on simulated compensation transfer poorly to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation\
**Authors:** Can Liu¹, Jinkui Cao², Yu Sheng³,⁴*\
**Journal:** *Journal of NeuroEngineering and Rehabilitation*

# Supplementary Figure S1

![](../figures/FigureS1.png){width=15.0cm}

%% Image Caption **Supplementary Figure S1.** Kinect left-shoulder tracking artifact in P08 (Rch_Fwr_Bck_L_2) and unaffected spine-only forward lean. Sustained ShoulderLeft jump/lock (>7.6 s, yellow shading) drives continuous false alarms in ShElev and TrRot, whereas spine-only LnFwr (using only SpineBase and SpineShoulder) remains smooth and tracks all 4 true lean peaks below the 9.32° healthy threshold, motivating indicator-specific artifact removal (Supplementary Table S2).

{{< pagebreak >}}

# Supplementary Table S1

%% Table Caption **Supplementary Table S1.** Supervised ML/DL comparator hyperparameters, class-imbalance handling, and threshold selection (TRIPOD+AI Item 12).

| Model | Input Representation | Architecture / Hyperparameters | Imbalance Handling | Training & Seed | Binary Thresholding |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RF (Biomech) | 32-dim causal frame features + fold-local StandardScaler | 200 trees, max_depth = 8 | class_weight = balanced | Fit strictly on H01–H10; random_state = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| GBDT (Biomech) | 32-dim causal frame features + StandardScaler | 80 trees, max_depth = 3, lr = 0.08, subsample = 0.8 | Unweighted deviance loss | Fit strictly on H01–H10; random_state = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| MLP (Biomech) | 32-dim causal frame features + StandardScaler | Hidden layers (64, 32), L2 α = 0.01, max_iter = 600, early_stopping = True | Unweighted log-loss | Fit strictly on H01–H10; random_state = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| ST-GCN Only (Lightweight ST-GCN-style) | Causal trailing 15-frame (0.5 s) root-centered 21-joint clips (omits 4 distal finger tips) | GraphLinearBlock + 1D temporal pyramid | Inverse-frequency weighted CrossEntropyLoss | 12 epochs, batch 256, AdamW (lr = 1e-3, wd = 1e-2), CosineAnnealingLR, 6 MC-dropout passes averaged, seed = 42 | Youden's *J* on H01–H10 (120 quantiles) |
| Biomech-STGCN (Lightweight Dual-Stream) | Dual-stream: 15-frame 21-joint clips + 8 instantaneous causal biomechanical features | Skeleton ST-GCN-style branch fused with biomechanical MLP branch | Inverse-frequency weighted CrossEntropyLoss | 12 epochs, batch 256, AdamW (lr = 1e-3, wd = 1e-2), CosineAnnealingLR, 6 MC-dropout passes averaged, seed = 42 | Youden's *J* on H01–H10 (120 quantiles) |

%% Table Note All model parameters were verified identically against locked Git commit 721707c.

# Supplementary Table S2

%% Table Caption **Supplementary Table S2.** Post-hoc sensitivity analyses: indicator-specific artifact removal, ±0.5 s boundary tolerance, and blinded clinical audit stratification.

| Analysis & Stratum | Class / Scope | Metric Summary | Primary → Sensitivity Result |
| :--- | :--- | :--- | :--- |
| Artifact Removal (Jump-Only, Non-Circular) | ShElev / TrRot / LnFwr | Artifact frames: 1.66% / 1.66% / 8.40% | AUC: 0.695→0.697 / 0.737→0.740 / 0.649→0.649; NoComp%: 14.6→14.3% / 14.6→14.1% / 13.7→14.0% |
| Artifact Removal (Jump + ShLock) | ShElev (circular) / TrRot | Artifact frames: 5.27% (24.8% / 24.3% of NoComp alarms) | AUC: 0.695→0.676 / 0.737→0.764; NoComp%: 14.6→11.5% / 14.6→11.4% |
| Boundary Offset & ±0.5 s Collar | ShElev / TrRot / LnFwr | TrRot offset: −0.32 s onset, +0.47 s end (22/38 det) | NoComp%: 14.6→14.1% / 14.6→12.9% / 13.7→13.9% |
| Blinded Audit (All 24 / Gradable 23) | 12 FA + 12 TP clips | κ = 0.510 binary, 0.531 4-class (n=23: 0.493 / 0.504) | FA consensus comp: 4/12 (33.3%) [n=11: 3/11 (27.3%); artifact-free 2/6 (33.3%)]; TP consensus: 6/12 (50.0%; exact class 1/12) |

%% Table Note Jump-Only uses strictly the joints entering each indicator (SpineShoulder & ShoulderLeft/Right for ShElev/TrRot; SpineBase & SpineShoulder for LnFwr).

# Supplementary Table S3

%% Table Caption **Supplementary Table S3.** IRDS patient-only internal cross-validation (15 rehabilitation patients, 1,110 trials; subject-disjoint 15-fold LOSO and 5-fold Group K-fold) versus non-subject-disjoint leaked random 5-fold splits (Deviation D3).

| Validation Protocol | Model | Patient ROC-AUC (95% CI) | Macro F1 | Incorrect-Trial Recall |
| :--- | :--- | :---: | :---: | :---: |
| 15-Fold LOSO (Subject-Disjoint) | RF (Biomech) | 0.751 (0.658–0.825) | 0.694 | 0.603 |
| 15-Fold LOSO (Subject-Disjoint) | GBDT (Biomech) | 0.720 (0.629–0.793) | 0.654 | 0.547 |
| 15-Fold LOSO (Subject-Disjoint) | MLP (Biomech) | 0.789 (0.721–0.867) | 0.720 | 0.642 |
| 5-Fold Group K-Fold (Subject-Disjoint) | RF (Biomech) | 0.722 (0.631–0.793) | 0.675 | 0.529 |
| 5-Fold Group K-Fold (Subject-Disjoint) | GBDT (Biomech) | 0.725 (0.650–0.790) | 0.658 | 0.537 |
| 5-Fold Group K-Fold (Subject-Disjoint) | MLP (Biomech) | 0.784 (0.722–0.852) | 0.704 | 0.588 |
| 5-Fold Group K-Fold (Subject-Disjoint) | ST-GCN (Skeleton Only) | 0.736 (0.642–0.808) | 0.640 | 0.479 |
| 5-Fold Group K-Fold (Subject-Disjoint) | Dual-Stream Biomech-STGCN | 0.748 (0.671–0.814) | 0.675 | 0.582 |
| 5-Fold Random Split (Leaked) | RF (Biomech) | 0.943 (0.907–0.963) | 0.883 | 0.825 |
| 5-Fold Random Split (Leaked) | GBDT (Biomech) | 0.919 (0.872–0.945) | 0.863 | 0.805 |
| 5-Fold Random Split (Leaked) | MLP (Biomech) | 0.920 (0.868–0.950) | 0.848 | 0.792 |
| 5-Fold Random Split (Leaked) | ST-GCN (Skeleton Only) | 0.893 (0.812–0.928) | 0.839 | 0.763 |
| 5-Fold Random Split (Leaked) | Dual-Stream Biomech-STGCN | 0.945 (0.906–0.961) | 0.879 | 0.827 |

%% Table Note All values computed strictly on the 15 complete IRDS rehabilitation patients (IDs 201–207 and 209–216; 596 correct, 514 incorrect; excluding interrupted Subject 217 and ambiguous CorrectLabel = 3; healthy controls excluded from validation) under locked commit 721707c. Subject-clustered Bootstrap 95% CIs used B = 1,000 resamples. Prior leakage-controlled benchmarking on IRDS was established by Zhu, Xiang, and Tian [@zhu2026]; this internal audit is therefore separated into Additional file 1 as confirmatory context rather than a primary claim.

%% References Title Reference
