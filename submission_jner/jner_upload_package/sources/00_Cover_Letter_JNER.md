%% Title Cover Letter

%% Author November 29, 2026\
To the Editor-in-Chief,\
*Journal of NeuroEngineering and Rehabilitation*

Dear Editor-in-Chief,

We submit our original research manuscript entitled **"Brief patient-level threshold calibration did not rescue skeleton-based compensation detection after stroke: healthy-simulation transfer, single-clip calibration, and alarm burden"** by Can Liu, Jinkui Cao, and Yu Sheng for consideration for publication as a Research Article in the *Journal of NeuroEngineering and Rehabilitation* (JNER).

Markerless 3D skeleton tracking is widely studied as a way to give continuous movement-quality feedback after stroke without a therapist present. Earlier work on the Toronto Rehab Stroke Pose (TRSP) dataset established that detectors trained on healthy volunteers simulating compensations degrade when transferred to stroke survivors. Our study asks why they fail in real-time operation and whether calibrating thresholds on a brief patient clip, or on other patients, recovers performance.

Under a version-controlled analysis plan with timestamped Git lock commits (721707c, c010045, 8e330cd, and 43b883b; not registered with a third-party registry), we evaluated these questions on TRSP (10 healthy controls, 9 stroke patients; 34 sequences, 20,935 frames) and two corroborating public cohorts (NTU *02Kinect+IMU*, *N* = 26; IntelliRehabDS, *n* = 15 mixed neurological/orthopedic patients). We conceived the patient-level calibration analysis (Deviation D9) and its task-matched sensitivity analysis (Deviation D10) after inspecting prior results and locked each before any corresponding calibration code was written or run. The main findings are:

1. Healthy-tuned detectors produced a heavy real-time alarm burden. Across causal biomechanical indicators, tabular classifiers (RF, GBDT, MLP), and causal spatio-temporal graph networks (ST-GCN, Biomech-STGCN) locked on healthy controls and tested zero-shot on TRSP stroke patients, frame-level F1 was 0.000–0.278 and false alarms occupied 2.6%–47.9% of non-compensatory time (2.92–18.56 false alarms/min), even when axial trunk-rotation ranking AUC reached 0.85. Healthy scripted compensations were larger than spontaneous post-stroke compensations (+19.11° forward lean, +5.06° axial rotation, +0.05 torso-normalized units shoulder elevation), and patients' non-compensatory posture shifts overlapped the healthy thresholds.
2. Within-session patient threshold calibration and cross-patient thresholds did not improve detection. Under the locked calibration protocol (Deviation D9; 4,731 calibration frames vs. 16,204 held-out evaluation frames), calibrating each patient's threshold on their own non-compensatory segment (primary unfloored C1-free Q95) did not improve axial trunk rotation over healthy thresholds (ΔNoComp alarm time +3.9% [95% CI −12.0% to +16.8%], Δevent detection −0.028 [−0.245 to +0.243], ΔF1 −0.034 [−0.137 to +0.069]). Conservative floored calibration (C1-floor Q95) lowered rotation alarm time (13.7% to 7.9%) by moving along the same operating curve (detection 0.611 to 0.500; F1 0.247), and cross-patient thresholds (C3) worsened F1 (0.175) and raised shoulder-elevation alarms to 46.0%. Per-patient results diverged sharply, including when calibration and evaluation clips used the same task (P01 NoComp alarm time rose from 11.5% to 40.4%). Extending calibration from 3 s to the full clip (5.6–23.8 s) raised detection to 0.583 but never brought NoComp alarm time below the healthy baseline (15.3%–18.5% vs. 13.7%).
3. Random frame splits inflated TRSP patient AUC by +0.35 to +0.89 (to 0.962–0.998). In NTU *02Kinect+IMU*, spontaneous post-stroke trunk excursions were also modest (forward lean 7.42° vs. 5.40° healthy, Holm *p* = 0.0252). In IntelliRehabDS, the locked compensation indicators showed no significant association with generic movement-error labels in a mixed neurological/orthopedic cohort.

The work suits *JNER* because it tests the most practical clinical remedy for transfer failure, patient-level threshold calibration, and finds that threshold adjustment alone did not overcome the overlap between compensatory and normal posture in these data. The results point future neurorehabilitation systems toward more discriminative sensing and representations.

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
