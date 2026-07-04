from __future__ import annotations

import argparse
import time

import pandas as pd
from sklearn.base import clone

from src.common.config import (
    GATEWAY_FEATURE_SETS,
    GATEWAY_FIGURES_DIR,
    GATEWAY_MODELS_DIR,
    GATEWAY_TABLES_DIR,
    RANDOM_STATE,
    RESPONSE_ACTIONS,
    ensure_runtime_dirs,
)
from src.common.data_loader import load_multiclass_data
from src.common.io_utils import save_joblib_model
from src.common.metrics import action_classification_report_df, gateway_action_metrics
from src.common.models import build_gateway_models
from src.common.plotting import plot_grouped_metric, plot_scatter, save_confusion_matrix
from src.data.feature_utils import apply_feature_set
from src.data.label_mapping import map_to_response_actions


def predict_actions_and_confidence(model, X: pd.DataFrame):
    if len(X) == 0:
        return pd.Series(dtype=object).to_numpy(), pd.Series(dtype=float).to_numpy()
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = pd.Index(model.classes_).to_numpy()
        indices = proba.argmax(axis=1)
        return classes[indices], proba[range(len(X)), indices]
    print("Gateway model does not expose predict_proba; using confidence=1.0 for all predictions.")
    pred = model.predict(X)
    return pred, pd.Series(1.0, index=range(len(X)), dtype=float).to_numpy()


def _parse_csv_list(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


def _save_gateway_plots(metrics: pd.DataFrame) -> None:
    plot_grouped_metric(
        metrics,
        "action_macro_f1",
        GATEWAY_FIGURES_DIR / "gateway_action_macro_f1_comparison.png",
        "Gateway Response Action Macro F1",
        "Action Macro F1",
    )
    plot_grouped_metric(
        metrics,
        "model_size_kb",
        GATEWAY_FIGURES_DIR / "gateway_model_size_comparison.png",
        "Gateway Model Size Comparison",
        "Model size (KB, log scale)",
        log_y=True,
    )
    plot_grouped_metric(
        metrics,
        "inference_time_per_1000_samples_ms",
        GATEWAY_FIGURES_DIR / "gateway_inference_time_comparison.png",
        "Gateway Inference Time Comparison",
        "Inference time per 1000 samples (ms, log scale)",
        log_y=True,
    )
    plot_scatter(
        metrics,
        "inference_time_per_1000_samples_ms",
        "action_macro_f1",
        "model_size_kb",
        GATEWAY_FIGURES_DIR / "gateway_tradeoff_scatter_full.png",
        "Gateway Action Classification Tradeoff",
        "Inference time per 1000 samples (ms)",
        "Action Macro F1",
        None,
    )


def run_gateway_training(args: argparse.Namespace) -> pd.DataFrame:
    ensure_runtime_dirs()
    X_train, X_test, y_train_raw, y_test_raw, _ = load_multiclass_data()
    y_train = map_to_response_actions(y_train_raw)
    y_test = map_to_response_actions(y_test_raw)

    all_models = build_gateway_models(args.random_state)
    requested_models = _parse_csv_list(args.models, list(all_models.keys()))
    requested_features = _parse_csv_list(args.feature_sets, GATEWAY_FEATURE_SETS)
    unknown = sorted(set(requested_models) - set(all_models))
    if unknown:
        raise ValueError(f"Unknown gateway models: {unknown}. Available: {list(all_models)}")

    rows: list[dict] = []
    for model_name in requested_models:
        for feature_set in requested_features:
            print(f"Training gateway model={model_name}, feature_set={feature_set}.")
            X_train_sel, X_test_sel, features = apply_feature_set(X_train, X_test, "gateway", feature_set)
            model = clone(all_models[model_name])

            start = time.perf_counter()
            model.fit(X_train_sel, y_train)
            train_time_sec = time.perf_counter() - start

            model_path = GATEWAY_MODELS_DIR / f"{model_name}_{feature_set}.joblib"
            model_size = save_joblib_model(model, model_path)
            print(f"Saved gateway model: {model_path}")

            start = time.perf_counter()
            y_pred, confidence = predict_actions_and_confidence(model, X_test_sel)
            inference_time_sec = time.perf_counter() - start

            report_path = (
                GATEWAY_TABLES_DIR / f"gateway_action_classification_report_{model_name}_{feature_set}.csv"
            )
            action_classification_report_df(y_test, y_pred).to_csv(report_path, index=False)
            print(f"Saved classification report: {report_path}")

            save_confusion_matrix(
                y_test,
                y_pred,
                labels=RESPONSE_ACTIONS,
                path=GATEWAY_FIGURES_DIR / f"gateway_confusion_{model_name}_{feature_set}.png",
                title=f"Gateway Response Confusion: {model_name} {feature_set}",
                xlabel="Predicted response action",
                ylabel="True response action",
            )

            rows.append(
                gateway_action_metrics(
                    y_true=y_test,
                    y_pred=y_pred,
                    confidence=confidence,
                    model_name=model_name,
                    feature_set=feature_set,
                    feature_count=len(features),
                    train_time_sec=train_time_sec,
                    inference_time_sec=inference_time_sec,
                    model_size_kb=model_size,
                )
            )

    metrics = pd.DataFrame(rows)
    metrics_path = GATEWAY_TABLES_DIR / "gateway_action_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"Saved gateway metrics: {metrics_path}")

    best = metrics.sort_values(
        ["action_macro_f1", "inference_time_per_1000_samples_ms", "model_size_kb"],
        ascending=[False, True, True],
    )
    best_path = GATEWAY_TABLES_DIR / "gateway_best_models.csv"
    best.to_csv(best_path, index=False)
    print(f"Saved gateway best models: {best_path}")
    _save_gateway_plots(metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run gateway-side response action experiments.")
    parser.add_argument("--models", default=None, help="Comma-separated gateway model names.")
    parser.add_argument("--feature-sets", default=None, help="Comma-separated feature sets: top10,top20,all.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_gateway_training(args)


if __name__ == "__main__":
    main()
