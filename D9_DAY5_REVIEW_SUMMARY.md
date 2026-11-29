# Deviation D9 — Patient-Level Calibration Results Summary (For Day-5 Review)

- **Pre-Execution Lock Commit**: `8e330cdd18d88cb2e04a6149370c45f1def15b92` (`8e330cd`, 2026-11-29 19:57:30 +08:00, `ANALYSIS_PLAN.md` v1.5)
- **Implementation Script**: `scripts/run_d9_patient_calibration.py` (written and executed strictly after commit `8e330cd`)
- **Leakage Verification**: `CAL = 9` sequences (`4,731` frames, `seq[0]` alphabetically per patient); `EVAL = 25` sequences (`16,204` frames, `491.1 s` NoComp, `seq[1..end]`); `CAL ∩ EVAL = ∅`; `4,731 + 16,204 = 20,935`; `C3` strictly excludes all sequences of target patient $i$.
- **Recommended Paper Title (Per Protocol Branch 2 — Calibration Effect Limited)**:
  > *How much patient data does skeleton-based compensation detection need? Healthy-simulation transfer and patient-level calibration after stroke*

---

## 1. Main Calibration Strategies on Fixed Held-Out EVAL (25 Sequences, 9 Patients)

| Class (`n` pos / ev) | Strategy | Median Threshold [IQR] | Event Det. ≥10f (95% CI) | NoComp Alarm% (95% CI) | Frame F1 (95% CI) | Tradeoff Index (Det − NoComp) | FA/min |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TrRot** (5 / 36, **Primary**) | **C0 (Healthy Locked)** | 9.22° [9.22–9.22] | 0.611 (0.000–0.833) | 13.7% (5.5%–25.6%) | 0.252 (0.000–0.387) | 0.474 (−0.053 to 0.691) | 5.38 |
| TrRot | **C1-free (Q95, Primary)** | 9.21° [5.76–11.01] | 0.583 (0.000–1.000) | 17.6% (8.1%–29.4%) | 0.219 (0.000–0.396) | 0.407 (−0.110 to 0.749) | 4.89 |
| TrRot | C1-free (Q90) | 8.21° [4.89–9.90] | 0.583 (0.000–1.000) | 19.9% (9.6%–32.4%) | 0.204 (0.000–0.372) | 0.385 (−0.124 to 0.723) | 5.50 |
| TrRot | C1-free (Q99) | 11.41° [6.56–12.14] | 0.444 (0.000–0.822) | 13.5% (4.0%–25.6%) | 0.220 (0.000–0.435) | 0.310 (−0.170 to 0.645) | 4.28 |
| TrRot | **C1-floor (Q95, Conserv.)** | 9.22° [9.22–11.01] | 0.500 (0.000–0.800) | **7.9% (3.7%–13.6%)** | 0.247 (0.000–0.399) | 0.421 (−0.042 to 0.691) | 3.54 |
| TrRot | **C1-unlabeled (Q95)** | 9.21° [5.75–11.05] | 0.583 (0.000–1.000) | 17.6% (8.1%–29.4%) | 0.219 (0.000–0.395) | 0.407 (−0.110 to 0.749) | 5.01 |
| TrRot | **C3 (Cross-Patient LOSO)** | 7.86° [7.83–8.00] | 0.528 (0.000–0.807) | 16.2% (5.9%–30.6%) | 0.175 (0.000–0.274) | 0.366 (−0.064 to 0.627) | 6.60 |
| **ShElev** (3 / 16, Exploratory) | **C0 (Healthy Locked)** | 0.038 [0.038–0.038] | 0.312 (0.000–0.833) | 12.8% (4.4%–23.7%) | 0.082 (0.000–0.157) | 0.185 (−0.144 to 0.692) | 5.25 |
| ShElev | **C1-free (Q95)** | 0.031 [0.010–0.055] | 0.250 (0.000–0.500) | 27.8% (11.4%–42.6%) | 0.033 (0.000–0.116) | −0.028 (−0.350 to 0.221) | 11.85 |
| ShElev | C1-floor (Q95) | 0.038 [0.038–0.055] | 0.188 (0.000–0.500) | 9.6% (4.2%–17.4%) | 0.057 (0.000–0.142) | 0.091 (−0.142 to 0.405) | 4.89 |
| ShElev | C1-unlabeled (Q95) | 0.031 [0.010–0.051] | 0.250 (0.000–0.500) | 27.7% (11.3%–42.4%) | 0.036 (0.000–0.126) | −0.027 (−0.346 to 0.221) | 11.61 |
| ShElev | C3 (Cross-Patient LOSO) | 0.009 [−0.007–0.009] | 0.562 (0.250–1.000) | 46.0% (29.5%–64.0%) | 0.044 (0.002–0.097) | 0.102 (−0.227 to 0.514) | 12.83 |
| **LnFwr** (1 / 4 [P08], Desc.) | **C0 (Healthy Locked)** | 9.32° [9.32–9.32] | 0.000 (desc., n=1) | 17.8% (2.6%–30.1%) | 0.000 (desc., n=1) | −0.178 (desc., n=1) | 5.86 |
| LnFwr | **C1-free (Q95)** | 0.39° [0.12–1.23] | 1.000 (desc., n=1) | 40.5% (25.2%–51.5%) | 0.026 (desc., n=1) | 0.595 (desc., n=1) | 12.83 |
| LnFwr | C1-floor (Q95) | 9.32° [9.32–9.32] | 0.000 (desc., n=1) | 17.8% (2.6%–30.1%) | 0.000 (desc., n=1) | −0.178 (desc., n=1) | 5.86 |
| LnFwr | C1-unlabeled (Q95) | 0.39° [0.29–1.53] | 1.000 (desc., n=1) | 39.7% (24.3%–50.9%) | 0.026 (desc., n=1) | 0.603 (desc., n=1) | 12.58 |
| LnFwr | C3 (Cross-Patient LOSO) | −1.51° [−1.54 to −1.50] | 1.000 (desc., n=1) | 57.0% (40.7%–69.3%) | 0.019 (desc., n=1) | 0.430 (desc., n=1) | 12.71 |

---

## 2. Pre-Specified Paired Deltas vs. C0 (Primary Highlighted)

| Class | Comparison | Δ NoComp Alarm% (95% CI) | Δ Event Det. ≥10f (95% CI) | Δ Frame F1 (95% CI) | Δ Tradeoff Index (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **TrRot** | **C1-free (Q95) − C0 [PRIMARY]** | **+3.9% (−12.0% to +16.8%)** | **−0.028 (−0.245 to +0.243)** | **−0.034 (−0.137 to +0.069)** | **−0.067 (−0.273 to +0.143)** |
| TrRot | C1-floor (Q95) − C0 | −5.8% (−17.1% to +0.0%) | −0.111 (−0.245 to +0.000) | −0.005 (−0.070 to +0.062) | −0.053 (−0.146 to +0.045) |
| TrRot | C1-unlabeled (Q95) − C0 | +3.9% (−11.9% to +16.7%) | −0.028 (−0.245 to +0.243) | −0.034 (−0.136 to +0.068) | −0.067 (−0.274 to +0.143) |
| TrRot | C3 (Cross-Patient LOSO) − C0 | +2.5% (−0.4% to +5.7%) | −0.083 (−0.243 to +0.000) | −0.077 (−0.210 to +0.000) | −0.108 (−0.245 to −0.021) |
| ShElev | C1-free (Q95) − C0 | +15.0% (−3.4% to +31.7%) | −0.062 (−0.333 to +0.167) | −0.050 (−0.087 to +0.032) | −0.213 (−0.544 to +0.028) |
| ShElev | C1-floor (Q95) − C0 | −3.1% (−9.7% to +0.0%) | −0.125 (−0.333 to +0.000) | −0.025 (−0.027 to +0.000) | −0.094 (−0.300 to +0.003) |
| ShElev | C3 (Cross-Patient LOSO) − C0 | +33.3% (+21.3% to +48.7%) | +0.250 (+0.167 to +0.333) | −0.038 (−0.079 to +0.038) | −0.083 (−0.252 to +0.073) |
| LnFwr | C1-free (Q95) − C0 | +22.7% (+14.0% to +34.5%) | +1.000 (desc., n=1) | +0.026 (desc., n=1) | +0.773 (desc., n=1) |

---

## 3. Why Single-Sequence Calibration Failed (Patient-Level Mechanism + Sensitivities)

1. **Cross-task & inter-repetition threshold instability (`d9_per_patient_thresholds_and_eval.csv`)**:
   - On `TrRot`, `C1-free(Q95)` sharply reduced false alarms in high-variability patients (`P05`: 52.3% → 5.5%; `P07`: 21.2% → 6.1%; `P08`: 25.5% → 22.5% with 100% detection), **but severely inflated false alarms in patients whose single calibration clip (`seq[0]`) was quiet** (`P01`: 11.5% → 40.4%, `τ = 2.15°`; `P03`: 8.7% → 33.5%, `τ = 5.76°`; `P04`: 6.5% → 30.3%, `τ = 5.98°`, mostly calibrating on forward reaching `Fwr_L` and testing on side-to-side reaching `Sd2Sd`).
   - Consequently, **`C1-floor(Q95)` protected quiet patients from threshold collapse** while suppressing noisy patients (`TrRot` NoComp 13.7% → 7.9%, FA/min 5.38 → 3.54), but traded away event detection (0.611 → 0.500) with unchanged F1 (0.252 → 0.247) — sliding along the same operating curve rather than improving separation.
2. **Dose–Response (`3 s → 5 s → 10 s → 15 s → Full`)**:
   - On `TrRot`, longer calibration raised detection from `0.444` (`3–5 s`) to `0.583` (`15 s / Full`; confirmed in the uncensored `≥15 s` 4-patient subset: `0.316 → 0.579`), while NoComp alarm time stayed flat at `15.3%–18.5%` (never improving over `C0`'s `13.7%`).
3. **C2 Case-Level Descriptive (`d9_c2_case_level_descriptive.csv`)**:
   - Executable only for `TrRot`: **1/5** (`P09`: 0% det / 0% NoComp under C0, C1-free, and C2); `ShElev`: **2/3** (`P03`: Det 0.000 → 0.333 but NoComp 3.6% → 30.0%, F1 0.100; `P08`: Det 0.833 → 0.667, NoComp 39.8% → 34.1%, F1 0.179); `LnFwr`: **0/1** (`P05` had 7 CAL events but 0 EVAL events).
4. **Pre-Calibration `Jump-Only` Artifact Sensitivity**:
   - Virtually identical to uncurated `CAL` (`ΔNoComp < 0.4%`, `ΔDet = 0.000`, `ΔF1 ≤ 0.001` across all 3 classes).
5. **Frozen `ST-GCN Only` Secondary Descriptive Analysis**:
   - On `TrRot`, `C1-free(Q95)` lifted detection `0.500 → 0.889` only by increasing NoComp alarm time `12.5% → 31.4%` (`FA/min 9.53 → 16.25`), leaving Frame F1 flat (`0.233 → 0.227`). On `ShElev`, detection remained `0.000` under all patient-level strategies (`C0/C1-free/C1-floor/C1-unlabeled`).

---

## 4. Generated Outputs
- **Tables (`outputs/tables/`)**: `d9_calibration_main_strategies.csv`, `d9_primary_paired_deltas.csv`, `d9_c2_case_level_descriptive.csv`, `d9_per_patient_thresholds_and_eval.csv`, `d9_dose_response_all9.csv`, `d9_dose_response_ge15s_4patients.csv`, `d9_jump_only_artifact_sensitivity.csv`, `d9_stgcn_only_secondary_descriptive.csv`
- **Figures (`outputs/figures/`)**: `D9_Figure4_calibration_operating_space.png`, `D9_Figure5_calibration_dose_response.png`
