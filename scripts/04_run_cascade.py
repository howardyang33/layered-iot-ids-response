from __future__ import annotations

import argparse
from types import SimpleNamespace

from src.cascade.run_cascade_experiments import run_cascade_experiments
from src.common.io_utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cascade threshold experiments.")
    parser.add_argument("--config", default="configs/cascade.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    namespace = SimpleNamespace(
        random_state=config.get("random_state", 42),
        terminal_thresholds=",".join(str(x) for x in config.get("terminal_thresholds", [])) if config.get("terminal_thresholds") else None,
        gateway_confidence_thresholds=",".join(str(x) for x in config.get("gateway_confidence_thresholds", [])) if config.get("gateway_confidence_thresholds") else None,
    )
    run_cascade_experiments(namespace)


if __name__ == "__main__":
    main()
