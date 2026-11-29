%% Title Cover Letter

%% Author November 29, 2026\
To the Editor-in-Chief,\
*Journal of NeuroEngineering and Rehabilitation*

Dear Editor-in-Chief,

We are pleased to submit our original research manuscript entitled **"Brief patient-level threshold calibration did not rescue skeleton-based compensation detection after stroke: healthy-simulation transfer, single-clip calibration, and alarm burden"** by Can Liu, Jinkui Cao, and Yu Sheng for consideration for publication as a Research Article in the *Journal of NeuroEngineering and Rehabilitation* (JNER).

Markerless 3D skeleton tracking is widely investigated to deliver continuous movement-quality feedback outside therapist supervision after stroke. Prior foundational studies—most notably on the Toronto Rehab Stroke Pose (TRSP) dataset—already established that detectors trained on healthy volunteers simulating compensations degrade when transferred to stroke survivors. The key unanswered engineering question for clinical deployment is therefore no longer merely *whether* healthy-tuned detectors fail, but *why* they fail in real-time operation and *whether calibrating thresholds on a brief patient clip (or across other patients) can rescue performance*.

Under a version-controlled analysis plan with timestamped Git lock commits (721707c, c010045, and 8e330cd; not a formal third-party pre-registration), we evaluated this question across TRSP (10 healthy controls, 9 stroke patients; 34 sequences, 20,935 frames) and two corroborating public cohorts (NTU *02Kinect+IMU*, *N* = 26; IntelliRehabDS, *n* = 15 mixed neurological/orthopedic patients); the patient-level calibration analysis (Deviation D9) was conceived after inspecting the primary zero-shot results but locked before any calibration code was written or run. Our main findings have direct implications for neurorehabilitation engineering and clinical deployment:

1. **Healthy-tuned transfer incurs severe real-time alarm burden driven by amplitude exaggeration:** Across strictly causal biomechanical indicators, tabular classifiers (RF, GBDT, MLP), and causal spatio-temporal graph neural networks (ST-GCN, Biomech-STGCN) locked on healthy controls and tested zero-shot on TRSP stroke patients, frame-level F1 remained 0.000–0.278 and false alarms occupied 2.6%–47.9% of non-compensatory time (2.92–18.56 false alarms/min), even when axial trunk-rotation ranking AUC reached 0.85. Healthy scripted compensations systematically exaggerated spontaneous post-stroke amplitudes (+19.11° forward lean, +5.06° axial rotation, +0.05 torso-normalized units shoulder elevation), while patient non-compensatory baseline shifts overlapped healthy thresholds.
2. **Pre-specified within-session patient threshold calibration and cross-patient thresholding do not rescue detection:** Under a locked calibration protocol (Deviation D9; 4,731 calibration frames vs. 16,204 held-out evaluation frames), calibrating each patient's threshold from their own non-compensatory segment (primary unfloored C1-free Q95) did not improve axial trunk rotation over healthy thresholds (ΔNoComp alarm time +3.9% [95% CI −12.0% to +16.8%], Δevent detection −0.028 [−0.245 to +0.243], ΔF1 −0.034 [−0.137 to +0.069]). Conservative floored calibration (C1-floor Q95) lowered rotation alarm time (13.7% to 7.9%) only by sliding along the same operating curve (detection 0.611 to 0.500; F1 0.247), while cross-patient thresholds (C3) worsened F1 (0.175) and inflated shoulder-elevation alarms to 46.0%. Per-patient calibration diverged sharply—even between same-task calibration and evaluation clips (P01 NoComp alarm jumped from 11.5% to 40.4%)—and extending calibration duration from 3 s to full clip (5.6–23.8 s) improved detection toward 0.583 without ever reducing NoComp alarm time below the healthy baseline (15.3%–18.5% vs. 13.7%).
3. **Leakage auditing and multi-cohort corroboration:** Non-subject-disjoint random frame splits inflated TRSP patient AUC by +0.35 to +0.89 (to 0.962–0.998). Independent NTU *02Kinect+IMU* validation corroborated modest spontaneous post-stroke trunk excursions (7.42° vs. 5.40° healthy forward lean, Holm *p* = 0.0252), while IntelliRehabDS demonstrated that compensation-specific locked indicators do not generalize to generic movement-error labels in a mixed neurological/orthopedic cohort.

We believe this work is a strong fit for *JNER* because it moves beyond restating healthy-to-patient transfer failure to directly test the most practical clinical remediation—patient-level threshold calibration—demonstrating that threshold adjustment alone cannot overcome intrinsic feature–posture overlap and pointing future neurorehabilitation systems toward more discriminative sensing and representations.

In accordance with *JNER* policies, we confirm that:

- This manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere.
- All authors have read and approved the final manuscript and agree to its submission to *JNER*.
- The study is reported in accordance with STARD 2015 (Additional file 2) and relevant TRIPOD+AI items (Additional file 3), accompanied by 5 main figures and complete supplementary figures, tables, and Git lock-commit timeline evidence in Additional file 1.
- All analysis code, locked protocol commits, verified numerical summaries, and de-identified blinded clinical audit records are publicly available on GitHub (https://github.com/sengyuxvc/stroke-compensation-transfer-eval) and archived on Zenodo (v1.1.0 DOI: https://doi.org/10.5281/zenodo.24652024; concept DOI: https://doi.org/10.5281/zenodo.24644340).
- The authors declare no competing interests.

Thank you for your time and consideration. We look forward to your editorial assessment.

Sincerely,

**Yu Sheng** (Corresponding Author)\
School of Basic Medical Sciences, Chengdu University of Traditional Chinese Medicine, Chengdu 611137, China;\
Department of Dermatology and Cosmetology, Chongqing Traditional Chinese Medicine Hospital (The First Affiliated Hospital of Chongqing University of Chinese Medicine), Chongqing 400021, China\
Email: shengyuxv@126.com\
ORCID: 0009-0003-1624-3760
