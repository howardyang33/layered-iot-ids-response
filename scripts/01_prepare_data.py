from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from src.common.io_utils import load_yaml
from src.data.prepare_multiclass10000 import prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare multiclass10000 from CICIoT2023 merged_csv files.")
    parser.add_argument("--config", default="configs/dataset.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    namespace = SimpleNamespace(
        raw_dir=Path(config.get("raw_dir", "data/raw")),
        out_dir=Path(config.get("out_dir", "data/processed")),
        data_tag=config.get("data_tag", "multiclass_10000"),
        max_per_class=config.get("max_per_class", 10000),
        test_size=config.get("test_size", 0.30),
        random_state=config.get("random_state", 42),
        chunk_size=config.get("chunk_size", 200000),
        drop_other=config.get("drop_other", True),
    )
    prepare_dataset(namespace)


if __name__ == "__main__":
    main()
