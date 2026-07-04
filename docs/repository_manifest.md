# Repository Manifest

## Paper-to-Code Mapping

- Data preparation for `multiclass_10000`
  - `src/data/prepare_multiclass10000.py`
- Raw/coarse/binary/response label mapping
  - `src/data/label_mapping.py`
- Selected feature loading and top-K feature handling
  - `src/data/feature_utils.py`
- Shared metric definitions
  - `src/common/metrics.py`
- Shared model definitions
  - `src/common/models.py`
- Shared dataset loading
  - `src/common/data_loader.py`
- Feature importance generation
  - `src/common/feature_selection.py`

## Experiment 1: Terminal Screening

- Main experiment runner
  - `src/terminal/run_terminal_experiments.py`
- Report and appendix figures
  - `src/terminal/make_terminal_figures.py`

Key outputs:

- `results/tables/terminal/terminal_binary_metrics.csv`
- `results/tables/terminal/terminal_binary_best_under_recall_constraint.csv`
- `results/figures/terminal/report/terminal_threshold_tradeoff.png`
- `results/figures/terminal/report/terminal_tradeoff_scatter.png`
- `results/figures/terminal/appendix/*.png`

## Experiment 2: Gateway Action Classification

- Main experiment runner
  - `src/gateway/run_gateway_experiments.py`
- Report and appendix figures
  - `src/gateway/make_gateway_figures.py`

Key outputs:

- `results/tables/gateway/gateway_action_metrics.csv`
- `results/tables/gateway/gateway_best_models.csv`
- `results/figures/gateway/report/*.png`
- `results/figures/gateway/appendix/*.png`

## Experiment 3: Cascade Threshold Experiment

- Main experiment runner
  - `src/cascade/run_cascade_experiments.py`
- Report and appendix figures
  - `src/cascade/make_cascade_figures.py`

Key outputs:

- `results/tables/cascade/cascade_threshold_metrics_extended.csv`
- `results/tables/cascade/cascade_best_configs_extended.csv`
- `results/tables/cascade/cascade_summary_by_combo.csv`
- `results/figures/cascade/report/*.png`
- `results/figures/cascade/appendix/*.png`

## Convenience Entry Points

- Data preparation
  - `scripts/01_prepare_data.py`
- Terminal experiments
  - `scripts/02_run_terminal.py`
- Gateway experiments
  - `scripts/03_run_gateway.py`
- Cascade experiments
  - `scripts/04_run_cascade.py`
- Figure generation
  - `scripts/05_make_figures.py`
