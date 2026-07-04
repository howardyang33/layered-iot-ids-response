from __future__ import annotations

import argparse
from types import SimpleNamespace

from src.common.feature_selection import run_gateway_feature_selection
from src.common.io_utils import load_yaml
from src.gateway.run_gateway_experiments import run_gateway_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run gateway action classification experiments.")
    parser.add_argument("--config", default="configs/gateway.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    feature_cfg = config.get("feature_selection", {})
    run_gateway_feature_selection(
        random_state=config.get("random_state", 42),
        n_estimators=feature_cfg.get("n_estimators", 100),
    )
    namespace = SimpleNamespace(
        models=",".join(config.get("models", [])) if config.get("models") else None,
        feature_sets=",".join(config.get("feature_sets", [])) if config.get("feature_sets") else None,
        random_state=config.get("random_state", 42),
    )
    run_gateway_training(namespace)


if __name__ == "__main__":
    main()
