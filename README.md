# Biomechanics-Guided Disentangled Rehabilitation Assessment

A leakage-controlled, biomechanics-guided, uncertainty-aware automated rehabilitation movement assessment and compensation feedback framework across **KIMORE**, **IntelliRehabDS (IRDS)**, and **UI-PRMD**.

## Project Structure

```text
rehab_assessment/
├── configs/
│   └── skeleton_schema.py      # Kinect v2 25-joint topology, bone graph, clinical compensation zones
├── data/
│   ├── raw/                    # Raw downloaded datasets (kimore/, irds/, ui_prmd/)
│   └── processed/              # Normalized, resampled .npz caches
├── src/
│   ├── datasets/
│   │   ├── preprocess.py       # Root-centering, torso scaling, SG smoothing, subject-disjoint splits
│   │   └── loaders.py          # Unified loaders for KIMORE, IRDS, UI-PRMD + synthetic benchmark
│   ├── features/
│   │   └── biomechanics.py     # Clinical ROM, LDLJ smoothness, symmetry, proximal compensation features
│   ├── models/
│   │   ├── baselines.py        # RF, LightGBM, MLP (strictly leakage-controlled)
│   │   └── dual_stream.py      # Dual-Stream Biomechanics + Lightweight ST-GCN/Attention + MC Uncertainty
│   └── evaluation/
│       └── clinical_triage.py  # ICC, Bland-Altman, Conformal 3-Zone Triage, Calibration (ECE/Brier), DCA
├── scripts/
│   ├── download_datasets.py    # Automated Zenodo downloader (IRDS, UI-PRMD) + KIMORE guide
│   └── run_experiment.py       # End-to-end training, ablation, leakage audit, and figure/table export
└── outputs/
    ├── figures/
    ├── tables/
    └── checkpoints/
```

## Quick Start

1. **Download public datasets (IRDS & UI-PRMD from Zenodo):**
   ```bash
   python3 scripts/download_datasets.py --datasets irds ui_prmd
   ```
   For **KIMORE**, download from Kaggle (`ex_kimore_dataset_full` or `Kimore_final`) or the official source and extract into `data/raw/kimore/`.

2. **Run end-to-end verification on synthetic clinical benchmark (no downloads required):**
   ```bash
   python3 scripts/run_experiment.py --dataset synthetic_kimore --n-splits 5
   python3 scripts/run_experiment.py --dataset synthetic_irds --n-splits 5
   ```

3. **Run on real downloaded datasets:**
   ```bash
   python3 scripts/run_experiment.py --dataset irds --data-dir data/raw/irds
   python3 scripts/run_experiment.py --dataset ui_prmd --data-dir data/raw/ui_prmd
   python3 scripts/run_experiment.py --dataset kimore --data-dir data/raw/kimore
   ```
