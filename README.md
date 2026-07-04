# Layered Lightweight IoT Intrusion Detection and Response

对应论文中文题目：`面向资源受限物联网的分层轻量级入侵检测与响应策略研究`

## Overview

This repository reproduces the experiments of a layered IoT intrusion detection and response pipeline:

1. **Terminal Layer**: lightweight Benign/Attack screening
2. **Gateway / Edge Layer**: defense action classification
3. **Cloud Review Layer**: low-confidence sample review without training a separate cloud model

The goal is not to maximize a single accuracy number with a complex model. The focus is deployment-oriented trade-offs under resource-constrained IoT settings.

## Dataset

- Dataset: **CICIoT2023** merged CSV traffic features
- This repository does **not** include raw data
- This repository does **not** include processed data, pretrained models, or generated figures
- Download the dataset yourself and place the CSV files into `data/raw/`

The experiments use one unified processed split:

- `multiclass_10000`

The preparation script reads the raw merged CSV files and generates:

- `data/processed/multiclass_10000/multiclass_X_train.csv`
- `data/processed/multiclass_10000/multiclass_X_test.csv`
- `data/processed/multiclass_10000/multiclass_y_train.csv`
- `data/processed/multiclass_10000/multiclass_y_test.csv`

Do not commit any dataset files into GitHub.

## Label Mapping

### Coarse attack classes

- Benign
- DDoS
- DoS
- Recon
- Web-based
- Brute Force
- Spoofing
- Mirai

### Response actions

- Benign -> Allow
- DDoS / DoS / Mirai -> Flood_Control
- Recon -> Recon_Block
- Web-based / Brute Force -> App_Auth_Protection
- Spoofing -> Spoofing_Isolation

## Environment

Recommended Python version:

- Python 3.10+

Install dependencies:

```bash
pip install -r requirements.txt
```

If `lightgbm` cannot be installed in your environment, the gateway script will skip LightGBM models and continue with the remaining models.

## Repository Structure

```text
layered-iot-ids-response/
├── configs/
├── data/
├── docs/
├── results/
├── scripts/
└── src/
```

Key code modules:

- `src/data/prepare_multiclass10000.py`
- `src/data/label_mapping.py`
- `src/common/metrics.py`
- `src/common/models.py`
- `src/terminal/run_terminal_experiments.py`
- `src/gateway/run_gateway_experiments.py`
- `src/cascade/run_cascade_experiments.py`
- `src/terminal/make_terminal_figures.py`
- `src/gateway/make_gateway_figures.py`
- `src/cascade/make_cascade_figures.py`

## Reproduction Workflow

### Step 1. Prepare data

```bash
python scripts/01_prepare_data.py --config configs/dataset.yaml
```

This prepares the fixed `multiclass_10000` split from the raw CICIoT2023 merged CSV files.

### Step 2. Run terminal-side experiments

```bash
python scripts/02_run_terminal.py --config configs/terminal.yaml
```

This script:

1. runs terminal feature selection
2. trains the terminal models
3. evaluates multiple attack thresholds
4. writes results to `results/tables/terminal/`

### Step 3. Run gateway-side experiments

```bash
python scripts/03_run_gateway.py --config configs/gateway.yaml
```

This script:

1. runs gateway feature selection
2. trains gateway action classifiers
3. writes results to `results/tables/gateway/`

### Step 4. Run cascade threshold experiments

```bash
python scripts/04_run_cascade.py --config configs/cascade.yaml
```

This script evaluates the six final cascade combinations:

- C1: LR top20 + LightGBM-base all
- C2: Shallow DT depth5 top20 + LightGBM-base all
- C3: Shallow DT depth8 top20 + LightGBM-base all
- C4: Small RF top20 + LightGBM-base all
- C5: Shallow DT depth5 top20 + Shallow DT depth8 top20
- C6: Shallow DT depth5 top20 + LightGBM-base top20

The cloud stage is modeled as `Cloud_Review` only. No cloud deep model is trained in this repository.

### Step 5. Generate report and appendix figures

```bash
python scripts/05_make_figures.py
```

This generates the report-ready and appendix-ready figures under:

- `results/figures/terminal/`
- `results/figures/gateway/`
- `results/figures/cascade/`

## Output Layout

Generated outputs are written under `results/`, for example:

- `results/tables/terminal/`
- `results/tables/gateway/`
- `results/tables/cascade/`
- `results/figures/terminal/report/`
- `results/figures/terminal/appendix/`
- `results/figures/gateway/report/`
- `results/figures/gateway/appendix/`
- `results/figures/cascade/report/`
- `results/figures/cascade/appendix/`
- `results/models/`

The `results/` directory is ignored by Git.

## Reproducibility Notes

- Random seed: `42`
- Train/test split: fixed by the generated `multiclass_10000` split
- Feature importance: RandomForest feature importance fitted on the training split only
- Terminal metrics:
  - Attack Recall
  - Miss Rate
  - FPR
  - GW Load
  - model size
  - inference time
- Gateway metrics:
  - Action Accuracy
  - Action Macro F1
  - Weighted F1
  - Low-Confidence Ratio
  - model size
  - inference time
- Cascade metrics:
  - Miss Rate
  - GW Load
  - Cloud Ratio
  - Edge Macro F1
  - Local Infer. Time

## Notes

- No raw dataset is included
- No processed split is included
- No pretrained models are included
- No final paper figures are included
- Users must regenerate all outputs locally
- This repository does not process pcap files
- This repository does not use deep learning or GPU training

## Citation

If you use this repository, please cite the corresponding course paper.
