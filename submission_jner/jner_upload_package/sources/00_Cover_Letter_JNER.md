%% Title Cover Letter

%% Author November 29, 2026\
To the Editor-in-Chief,\
*Journal of NeuroEngineering and Rehabilitation*

Dear Editor-in-Chief,

We are pleased to submit our original research manuscript entitled **"Detectors tuned on simulated compensation transfer poorly to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation"** by Can Liu, Jinkui Cao, and Yu Sheng for consideration for publication as a Research Article in the *Journal of NeuroEngineering and Rehabilitation* (JNER).

Markerless 3D skeleton tracking is widely studied to deliver scalable movement-quality feedback outside therapist-supervised sessions after stroke. However, because spontaneous post-stroke compensations are sparse and heterogeneous, many published detectors and decision thresholds are trained or calibrated on healthy volunteers performing scripted simulations, and are frequently evaluated using non-subject-disjoint data splits. This study directly addresses the resulting translational gap across three publicly available 3D rehabilitation cohorts—the Toronto Rehab Stroke Pose (TRSP) dataset, IntelliRehabDS (IRDS), and the NTU Repetitive Motion Capture dataset (*02Kinect+IMU*)—under a version-controlled, locked analysis plan.

Our main findings have direct implications for neurorehabilitation engineering and clinical deployment:

1. **Simulated-to-spontaneous transfer fails clinically despite moderate-to-high ranking AUC:** Across strictly causal biomechanical indicators, tabular machine learning classifiers (RF, GBDT, MLP), and causal spatio-temporal graph neural networks (ST-GCN, Biomech-STGCN) trained exclusively on healthy controls and tested zero-shot on TRSP stroke patients, frame-level F1 remained 0.000–0.278 and false alarms occupied 2.6%–47.9% of non-compensatory time (2.92–18.56 false alarms/min). Even when axial trunk-rotation ranking AUC reached 0.85, applying healthy-tuned thresholds produced unacceptable real-time alarm burden.
2. **Quantified failure mechanisms and non-subject-disjoint leakage inflation:** Post-hoc analyses show that healthy scripted compensations systematically exaggerate movement amplitudes relative to spontaneous post-stroke compensations (+19.11° forward lean, +5.06° axial rotation, +0.05 torso-normalized units shoulder elevation), while patient non-compensatory seated shifts overlap healthy thresholds. We further separate the contributions of indicator-specific Kinect tracking artifacts, label-boundary offsets, scapular protraction confounding during seated reaching, and reference-label uncertainty (audited via a two-physician blinded stick-figure review), and demonstrate that random frame splits inflate TRSP patient AUC by +0.35 to +0.89 (to 0.962–0.998).
3. **External validation across two independent cohorts, including a mixed neurological/orthopedic cohort (IRDS):** Locked TRSP indicators did not significantly discriminate general movement error within IRDS patients after Holm–Bonferroni correction, whereas threshold-free causal-baseline excursions in NTU *02Kinect+IMU* showed larger trunk rotation and forward-lean excursions in stroke survivors than in controls (with age mismatch and execution differences transparently noted as confounders).

We believe this work is an especially strong fit for *JNER* because it bridges clinical neurorehabilitation assessment and algorithmic motion-tracking engineering, offers transparent failure-mode diagnostics aligned with recent benchmarks (such as Rehab-Pile and leakage-controlled IRDS evaluations), and provides concrete reporting and calibration recommendations for future real-time rehabilitation systems.

In accordance with *JNER* policies, we confirm that:

- This manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere.
- All authors have read and approved the final manuscript and agree to its submission to *JNER*.
- The study is reported in accordance with STARD 2015 (Additional file 2) and relevant TRIPOD+AI items (Additional file 3), with complete supplementary figures and tables in Additional file 1.
- All analysis code, locked protocol commits, verified numerical summaries, and de-identified blinded clinical audit records are publicly available on GitHub (https://github.com/sengyuxvc/stroke-compensation-transfer-eval) and archived on Zenodo (DOI: https://doi.org/10.5281/zenodo.24644341).
- The authors declare no competing interests.

Thank you for your time and consideration. We look forward to your editorial assessment.

Sincerely,

**Yu Sheng** (Corresponding Author)\
School of Basic Medical Sciences, Chengdu University of Traditional Chinese Medicine, Chengdu 611137, China;\
Department of Dermatology and Cosmetology, Chongqing Traditional Chinese Medicine Hospital (The First Affiliated Hospital of Chongqing University of Chinese Medicine), Chongqing 400021, China\
Email: shengyuxv@126.com\
ORCID: 0009-0003-1624-3760
