from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.config import GATEWAY_TABLES_DIR, TERMINAL_TABLES_DIR
from src.common.io_utils import require_file


def selected_feature_file(layer: str, feature_set: str) -> Path:
    if feature_set == "all":
        raise ValueError("The all feature set does not use a selected feature file.")
    if layer == "terminal":
        return TERMINAL_TABLES_DIR / f"selected_features_terminal_{feature_set}.txt"
    if layer == "gateway":
        return GATEWAY_TABLES_DIR / f"selected_features_gateway_{feature_set}.txt"
    raise ValueError(f"Unknown layer: {layer}")


def read_selected_features(layer: str, feature_set: str) -> list[str]:
    path = selected_feature_file(layer, feature_set)
    if layer == "terminal":
        hint = "Run feature selection first: python -m src.common.feature_selection --mode terminal_binary"
    else:
        hint = "Run feature selection first: python -m src.common.feature_selection --mode gateway_action"
    require_file(path, hint=hint)
    features = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not features:
        raise ValueError(f"Selected feature file is empty: {path}")
    return features


def apply_feature_set(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    layer: str,
    feature_set: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if feature_set == "all":
        features = list(X_train.columns)
    else:
        features = read_selected_features(layer, feature_set)
    missing = [feature for feature in features if feature not in X_train.columns]
    if missing:
        raise ValueError(f"Selected features are missing from X_train: {missing}")
    return X_train.loc[:, features], X_test.loc[:, features], features
