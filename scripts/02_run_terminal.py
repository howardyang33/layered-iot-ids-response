from __future__ import annotations

import argparse
from types import SimpleNamespace

from src.common.feature_selection import run_terminal_feature_selection
from src.common.io_utils import load_yaml
from src.terminal.run_terminal_experiments import run_terminal_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run terminal screening experiments.")
    parser.add_argument("--config", default="configs/terminal.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    feature_cfg = config.get("feature_selection", {})
    run_terminal_feature_selection(
        random_state=config.get("random_state", 42),
        n_estimators=feature_cfg.get("n_estimators", 100),
    )
    namespace = SimpleNamespace(
        models=",".join(config.get("models", [])) if config.get("models") else None,
        feature_sets=",".join(config.get("feature_sets", [])) if config.get("feature_sets") else None,
        thresholds=",".join(str(x) for x in config.get("thresholds", [])) if config.get("thresholds") else None,
        random_state=config.get("random_state", 42),
        recall_constraint=config.get("recall_constraint", 0.95),
    )
    run_terminal_training(namespace)


if __name__ == "__main__":
    main()
