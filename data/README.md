# Data Directory

This repository does not include the CICIoT2023 dataset.

Expected workflow:

1. Download the `merged_csv` feature files of CICIoT2023 yourself.
2. Put the raw CSV files into `data/raw/`.
3. Run `python scripts/01_prepare_data.py --config configs/dataset.yaml`.
4. The script will generate the processed split under `data/processed/multiclass_10000/`.

Do not commit raw or processed data into GitHub.
