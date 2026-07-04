# Experiment Protocol

## 1. Data Preparation

- Input: CICIoT2023 `merged_csv` raw feature files.
- Processing:
  - read all CSV files from `data/raw/`
  - detect label column automatically
  - normalize labels to eight coarse classes
  - drop `Other`
  - chunked class-balanced sampling with `max_per_class=10000`
  - train/test split with `test_size=0.30`, `random_state=42`
  - median imputation fitted on the training split

## 2. Terminal Screening

- Task: Benign vs Attack
- Feature sets: `top5`, `top10`, `top20`, `all`
- Thresholds: `0.05, 0.10, 0.20, 0.30, 0.40, 0.50`
- Metrics:
  - Attack Recall
  - Miss Rate
  - FPR
  - GW Load
  - model size
  - inference time

## 3. Gateway Action Classification

- Task: 5 response actions
- Actions:
  - Allow
  - Flood_Control
  - Recon_Block
  - App_Auth_Protection
  - Spoofing_Isolation
- Feature sets: `top10`, `top20`, `all`
- Confidence thresholds analyzed later:
  - `0.50, 0.60, 0.70, 0.80`

## 4. Cascade Threshold Experiment

- Terminal thresholds:
  - `0.05, 0.10, 0.20, 0.30, 0.40, 0.50`
- Gateway confidence thresholds:
  - `0.50, 0.60, 0.70, 0.80`
- Cloud side:
  - no model training
  - only count `Cloud_Review` ratio

## 5. Reproducibility

- Random seed: `42`
- Train/test split: fixed by processed `multiclass_10000`
- Results are regenerated from scripts and not stored in Git.
