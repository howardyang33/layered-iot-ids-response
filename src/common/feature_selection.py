from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.common.config import (
    GATEWAY_FIGURES_DIR,
    GATEWAY_TABLES_DIR,
    RANDOM_STATE,
    TERMINAL_FIGURES_DIR,
    TERMINAL_TABLES_DIR,
    ensure_runtime_dirs,
)
from src.common.data_loader import load_multiclass_data
from src.common.plotting import plot_feature_importance
from src.data.label_mapping import map_to_binary_labels, map_to_response_actions


def _save_importance_outputs(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    table_path: Path,
    figure_path: Path,
    selected_prefix: Path,
    top_values: list[int],
    random_state: int,
    n_estimators: int,
    title: str,
) -> None:
    print(f"Fitting RandomForest feature importance: n_estimators={n_estimators}.")
    start = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    print(f"Feature selection model fitted in {elapsed:.3f} sec.")

    importance = pd.DataFrame(
        {"feature": X_train.columns, "importance": rf.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.insert(0, "rank", range(1, len(importance) + 1))

    table_path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(table_path, index=False)
    print(f"Saved feature importance table: {table_path}")

    plot_feature_importance(importance, top_n=min(20, len(importance)), path=figure_path, title=title)

    for top_k in top_values:
        selected_path = selected_prefix.parent / f"{selected_prefix.name}_top{top_k}.txt"
        selected_features = importance.head(top_k)["feature"].tolist()
        selected_path.write_text("\n".join(selected_features), encoding="utf-8")
        print(f"Saved selected top-{top_k} features: {selected_path}")


def run_terminal_feature_selection(random_state: int, n_estimators: int) -> None:
    X_train, _, y_train_raw, _, _ = load_multiclass_data()
    y_train_binary = map_to_binary_labels(y_train_raw)
    _save_importance_outputs(
        X_train=X_train,
        y_train=y_train_binary,
        table_path=TERMINAL_TABLES_DIR / "feature_importance_terminal_binary.csv",
        figure_path=TERMINAL_FIGURES_DIR / "top20_features_terminal_binary.png",
        selected_prefix=TERMINAL_TABLES_DIR / "selected_features_terminal",
        top_values=[5, 10, 20],
        random_state=random_state,
        n_estimators=n_estimators,
        title="Top 20 Features for Terminal Binary Screening",
    )


def run_gateway_feature_selection(random_state: int, n_estimators: int) -> None:
    X_train, _, y_train_raw, _, _ = load_multiclass_data()
    y_train_actions = map_to_response_actions(y_train_raw)
    _save_importance_outputs(
        X_train=X_train,
        y_train=y_train_actions,
        table_path=GATEWAY_TABLES_DIR / "feature_importance_gateway_action.csv",
        figure_path=GATEWAY_FIGURES_DIR / "top20_features_gateway_action.png",
        selected_prefix=GATEWAY_TABLES_DIR / "selected_features_gateway",
        top_values=[10, 20],
        random_state=random_state,
        n_estimators=n_estimators,
        title="Top 20 Features for Gateway Response Actions",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Feature selection for the layered IoT IDS experiments."
    )
    parser.add_argument(
        "--mode",
        choices=["terminal_binary", "gateway_action", "both"],
        default="both",
        help="Which feature selection task to run.",
    )
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-estimators", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_runtime_dirs()
    if args.mode in ["terminal_binary", "both"]:
        print("Running terminal binary feature selection.")
        run_terminal_feature_selection(args.random_state, args.n_estimators)
    if args.mode in ["gateway_action", "both"]:
        print("Running gateway action feature selection.")
        run_gateway_feature_selection(args.random_state, args.n_estimators)


if __name__ == "__main__":
    main()
