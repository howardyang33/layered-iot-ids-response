from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.common.config import DATA_TAG, PROCESSED_DIR
from src.common.io_utils import require_file


@dataclass(frozen=True)
class MulticlassDatasetPaths:
    X_train: Path
    X_test: Path
    y_train: Path
    y_test: Path


def _first_existing(candidates: list[Path], description: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    listed = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Cannot find {description}. Checked:\n{listed}")


def find_multiclass_dataset(processed_dir: Path | None = None) -> MulticlassDatasetPaths:
    base = Path(processed_dir) if processed_dir else PROCESSED_DIR
    tagged = base / DATA_TAG

    if tagged.exists():
        return MulticlassDatasetPaths(
            X_train=_first_existing(
                [tagged / "multiclass_X_train.csv", tagged / "X_train.csv"],
                "multiclass X_train file",
            ),
            X_test=_first_existing(
                [tagged / "multiclass_X_test.csv", tagged / "X_test.csv"],
                "multiclass X_test file",
            ),
            y_train=_first_existing(
                [tagged / "multiclass_y_train.csv", tagged / "y_train.csv"],
                "multiclass y_train file",
            ),
            y_test=_first_existing(
                [tagged / "multiclass_y_test.csv", tagged / "y_test.csv"],
                "multiclass y_test file",
            ),
        )

    recursive = {
        "X_train": list(base.rglob("multiclass_X_train.csv")),
        "X_test": list(base.rglob("multiclass_X_test.csv")),
        "y_train": list(base.rglob("multiclass_y_train.csv")),
        "y_test": list(base.rglob("multiclass_y_test.csv")),
    }
    missing = [name for name, files in recursive.items() if not files]
    if missing:
        raise FileNotFoundError(
            f"Cannot find multiclass10000 processed files under {base}. "
            f"Missing: {missing}. Expected files like "
            f"{base / DATA_TAG / 'multiclass_X_train.csv'}"
        )
    return MulticlassDatasetPaths(
        X_train=recursive["X_train"][0],
        X_test=recursive["X_test"][0],
        y_train=recursive["y_train"][0],
        y_test=recursive["y_test"][0],
    )


def _read_label_file(path: Path) -> pd.Series:
    require_file(path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Label file is empty: {path}")
    if "label" in df.columns:
        series = df["label"]
    elif "category_label" in df.columns:
        series = df["category_label"]
    elif df.shape[1] == 1:
        series = df.iloc[:, 0]
    else:
        non_index_cols = [col for col in df.columns if not str(col).startswith("Unnamed")]
        if len(non_index_cols) == 1:
            series = df[non_index_cols[0]]
        else:
            raise ValueError(f"Cannot identify label column in {path}. Columns: {list(df.columns)}")
    return series.astype(str).reset_index(drop=True)


def load_multiclass_data(processed_dir: Path | None = None):
    paths = find_multiclass_dataset(processed_dir)
    print("Loading multiclass10000 processed data.")
    print(f"X_train: {paths.X_train}")
    print(f"X_test : {paths.X_test}")
    print(f"y_train: {paths.y_train}")
    print(f"y_test : {paths.y_test}")

    X_train = pd.read_csv(paths.X_train).reset_index(drop=True)
    X_test = pd.read_csv(paths.X_test).reset_index(drop=True)
    y_train = _read_label_file(paths.y_train)
    y_test = _read_label_file(paths.y_test)

    if len(X_train) != len(y_train):
        raise ValueError(f"X_train/y_train length mismatch: {len(X_train)} vs {len(y_train)}")
    if len(X_test) != len(y_test):
        raise ValueError(f"X_test/y_test length mismatch: {len(X_test)} vs {len(y_test)}")

    return X_train, X_test, y_train, y_test, paths
