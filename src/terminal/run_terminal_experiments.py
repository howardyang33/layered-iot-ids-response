from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.common.config import (
    RANDOM_STATE,
    TERMINAL_FEATURE_SETS,
    TERMINAL_FIGURES_DIR,
    TERMINAL_MODELS_DIR,
    TERMINAL_TABLES_DIR,
    TERMINAL_THRESHOLDS,
    ensure_runtime_dirs,
)
from src.common.data_loader import load_multiclass_data
from src.common.io_utils import save_joblib_model
from src.common.metrics import terminal_binary_metrics
from src.common.models import build_terminal_models
from src.common.plotting import plot_metric_vs_threshold, plot_scatter
from src.data.feature_utils import apply_feature_set
from src.data.label_mapping import map_to_binary_labels


def get_attack_scores(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        if "Attack" not in classes:
            raise ValueError(f"Model classes do not include Attack: {classes}")
        return proba[:, classes.index("Attack")]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if np.ndim(scores) > 1:
            scores = scores[:, -1]
        return 1.0 / (1.0 + np.exp(-scores))
    print("Model does not expose predict_proba or decision_function; using hard predictions as scores.")
    pred = pd.Series(model.predict(X)).astype(str)
    return np.where(pred == "Attack", 1.0, 0.0)


def predict_with_threshold(attack_scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(attack_scores >= threshold, "Attack", "Benign")


def _parse_csv_list(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


def _save_best_under_recall_constraint(metrics: pd.DataFrame, recall_constraint: float) -> None:
    best_path = TERMINAL_TABLES_DIR / "terminal_binary_best_under_recall_constraint.csv"
    candidates = metrics[metrics["recall_attack"] >= recall_constraint].copy()
    if candidates.empty:
        print(
            f"No terminal configuration reached recall_attack >= {recall_constraint:.2f}. "
            "Saving the 10 closest configurations instead."
        )
        candidates = metrics.sort_values(
            ["recall_attack", "false_positive_rate", "inference_time_per_1000_samples_ms"],
            ascending=[False, True, True],
        ).head(10)
    else:
        candidates = candidates.sort_values(
            ["missed_attack_rate", "gateway_workload_ratio", "inference_time_per_1000_samples_ms"],
            ascending=[True, True, True],
        )
    candidates.to_csv(best_path, index=False)
    print(f"Saved best terminal candidates: {best_path}")


def _save_terminal_plots(metrics: pd.DataFrame) -> None:
    plot_metric_vs_threshold(
        metrics,
        metric="recall_attack",
        path=TERMINAL_FIGURES_DIR / "terminal_recall_vs_threshold.png",
        title="Terminal Attack Recall vs Threshold",
        ylabel="Attack recall",
    )
    plot_metric_vs_threshold(
        metrics,
        metric="false_positive_rate",
        path=TERMINAL_FIGURES_DIR / "terminal_fpr_vs_threshold.png",
        title="Terminal False Positive Rate vs Threshold",
        ylabel="False positive rate",
    )
    plot_metric_vs_threshold(
        metrics,
        metric="gateway_workload_ratio",
        path=TERMINAL_FIGURES_DIR / "terminal_gateway_workload_vs_threshold.png",
        title="Gateway Workload Ratio vs Terminal Threshold",
        ylabel="Gateway workload ratio",
    )
    plot_scatter(
        metrics,
        x="inference_time_per_1000_samples_ms",
        y="recall_attack",
        size="model_size_kb",
        path=TERMINAL_FIGURES_DIR / "terminal_tradeoff_scatter_full.png",
        title="Terminal Lightweight Screening Tradeoff",
        xlabel="Inference time per 1000 samples (ms)",
        ylabel="Attack recall",
        label_columns=None,
    )


def run_terminal_training(args: argparse.Namespace) -> pd.DataFrame:
    ensure_runtime_dirs()
    X_train, X_test, y_train_raw, y_test_raw, _ = load_multiclass_data()
    y_train = map_to_binary_labels(y_train_raw)
    y_test = map_to_binary_labels(y_test_raw)

    all_models = build_terminal_models(args.random_state)
    requested_models = _parse_csv_list(args.models, list(all_models.keys()))
    requested_features = _parse_csv_list(args.feature_sets, TERMINAL_FEATURE_SETS)
    thresholds = [float(item) for item in _parse_csv_list(args.thresholds, [str(x) for x in TERMINAL_THRESHOLDS])]

    unknown = sorted(set(requested_models) - set(all_models))
    if unknown:
        raise ValueError(f"Unknown terminal models: {unknown}. Available: {list(all_models)}")

    rows: list[dict] = []
    for model_name in requested_models:
        for feature_set in requested_features:
            print(f"Training terminal model={model_name}, feature_set={feature_set}.")
            X_train_sel, X_test_sel, features = apply_feature_set(X_train, X_test, "terminal", feature_set)
            model = all_models[model_name]
            start = time.perf_counter()
            model.fit(X_train_sel, y_train)
            train_time_sec = time.perf_counter() - start

            model_path = TERMINAL_MODELS_DIR / f"{model_name}_{feature_set}.joblib"
            model_size = save_joblib_model(model, model_path)
            print(f"Saved terminal model: {model_path}")

            start = time.perf_counter()
            attack_scores = get_attack_scores(model, X_test_sel)
            inference_time_sec = time.perf_counter() - start

            for threshold in thresholds:
                y_pred = predict_with_threshold(attack_scores, threshold)
                rows.append(
                    terminal_binary_metrics(
                        y_true=y_test,
                        y_pred=y_pred,
                        task="terminal_binary",
                        model_name=model_name,
                        feature_set=feature_set,
                        feature_count=len(features),
                        attack_threshold=threshold,
                        train_time_sec=train_time_sec,
                        inference_time_sec=inference_time_sec,
                        model_size_kb=model_size,
                    )
                )

    metrics = pd.DataFrame(rows)
    metrics_path = TERMINAL_TABLES_DIR / "terminal_binary_metrics.csv"
    sweep_path = TERMINAL_TABLES_DIR / "terminal_binary_threshold_sweep.csv"
    metrics.to_csv(metrics_path, index=False)
    metrics.to_csv(sweep_path, index=False)
    print(f"Saved terminal metrics: {metrics_path}")
    print(f"Saved terminal threshold sweep: {sweep_path}")

    _save_best_under_recall_constraint(metrics, recall_constraint=args.recall_constraint)
    _save_terminal_plots(metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run terminal-side Benign/Attack screening experiments.")
    parser.add_argument("--models", default=None, help="Comma-separated terminal model names.")
    parser.add_argument("--feature-sets", default=None, help="Comma-separated feature sets: top5,top10,top20,all.")
    parser.add_argument("--thresholds", default=None, help="Comma-separated attack thresholds.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--recall-constraint", type=float, default=0.95)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_terminal_training(args)


if __name__ == "__main__":
    main()
