from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.common.config import (
    CASCADE_APPENDIX_DIR,
    CASCADE_COMBOS,
    CASCADE_FIGURES_DIR,
    CASCADE_MODELS_DIR,
    CASCADE_TABLES_DIR,
    GATEWAY_CONFIDENCE_THRESHOLDS,
    GATEWAY_MODELS_DIR,
    RESPONSE_ACTIONS,
    TERMINAL_MODELS_DIR,
    TERMINAL_THRESHOLDS,
    ensure_runtime_dirs,
)
from src.common.data_loader import load_multiclass_data
from src.common.io_utils import load_joblib_model, model_size_kb, save_joblib_model
from src.common.models import build_gateway_models, build_terminal_models
from src.common.plotting import plot_bar_counts, plot_heatmap
from src.data.feature_utils import apply_feature_set
from src.data.label_mapping import map_to_binary_labels, map_to_response_actions
from src.gateway.run_gateway_experiments import predict_actions_and_confidence
from src.terminal.run_terminal_experiments import get_attack_scores, predict_with_threshold


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _parse_float_list(value: str | None, default: list[float]) -> list[float]:
    if not value:
        return default
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _model_path(layer: str, model_name: str, feature_set: str) -> Path:
    if layer == "terminal":
        return TERMINAL_MODELS_DIR / f"{model_name}_{feature_set}.joblib"
    if layer == "gateway":
        return GATEWAY_MODELS_DIR / f"{model_name}_{feature_set}.joblib"
    raise ValueError(f"Unknown layer: {layer}")


def _train_required_terminal_model(
    model_name: str,
    feature_set: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_binary: pd.Series,
    random_state: int,
) -> Path:
    all_models = build_terminal_models(random_state)
    if model_name not in all_models:
        raise ValueError(f"Unknown terminal model={model_name}. Available: {list(all_models)}")
    X_train_sel, _, _ = apply_feature_set(X_train, X_test, "terminal", feature_set)
    model = clone(all_models[model_name])
    print(f"Training missing terminal model only: {model_name} {feature_set}.")
    model.fit(X_train_sel, y_train_binary)
    path = _model_path("terminal", model_name, feature_set)
    save_joblib_model(model, path)
    print(f"Saved missing terminal model: {path}")
    return path


def _train_required_gateway_model(
    model_name: str,
    feature_set: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_actions: pd.Series,
    random_state: int,
) -> Path:
    all_models = build_gateway_models(random_state)
    if model_name not in all_models:
        raise ValueError(
            f"Unknown or unavailable gateway model={model_name}. "
            "If this is LightGBM, install lightgbm or use a non-LightGBM gateway model."
        )
    X_train_sel, _, _ = apply_feature_set(X_train, X_test, "gateway", feature_set)
    model = clone(all_models[model_name])
    print(f"Training missing gateway model only: {model_name} {feature_set}.")
    model.fit(X_train_sel, y_train_actions)
    path = _model_path("gateway", model_name, feature_set)
    save_joblib_model(model, path)
    print(f"Saved missing gateway model: {path}")
    return path


def _ensure_model(
    layer: str,
    model_name: str,
    feature_set: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_binary: pd.Series,
    y_train_actions: pd.Series,
    random_state: int,
) -> Path:
    path = _model_path(layer, model_name, feature_set)
    if path.exists():
        return path
    if layer == "terminal":
        return _train_required_terminal_model(
            model_name,
            feature_set,
            X_train,
            X_test,
            y_train_binary,
            random_state,
        )
    return _train_required_gateway_model(
        model_name,
        feature_set,
        X_train,
        X_test,
        y_train_actions,
        random_state,
    )


def _edge_action_metrics(y_true_actions: pd.Series, y_pred_actions: np.ndarray) -> dict[str, float]:
    if len(y_true_actions) == 0:
        return {
            "edge_action_accuracy_on_resolved": np.nan,
            "edge_action_macro_precision_on_resolved": np.nan,
            "edge_action_macro_recall_on_resolved": np.nan,
            "edge_action_macro_f1_on_resolved": np.nan,
            "edge_action_weighted_f1_on_resolved": np.nan,
        }
    macro = precision_recall_fscore_support(
        y_true_actions,
        y_pred_actions,
        labels=RESPONSE_ACTIONS,
        average="macro",
        zero_division=0,
    )
    weighted = precision_recall_fscore_support(
        y_true_actions,
        y_pred_actions,
        labels=RESPONSE_ACTIONS,
        average="weighted",
        zero_division=0,
    )
    return {
        "edge_action_accuracy_on_resolved": accuracy_score(y_true_actions, y_pred_actions),
        "edge_action_macro_precision_on_resolved": macro[0],
        "edge_action_macro_recall_on_resolved": macro[1],
        "edge_action_macro_f1_on_resolved": macro[2],
        "edge_action_weighted_f1_on_resolved": weighted[2],
    }


def _blank_skip_rows(combo: dict, terminal_thresholds: list[float], gateway_thresholds: list[float], reason: str):
    rows = []
    for terminal_threshold in terminal_thresholds:
        for gateway_threshold in gateway_thresholds:
            rows.append(
                {
                    "cascade_id": combo["cascade_id"],
                    "terminal_model": combo["terminal_model"],
                    "terminal_feature_set": combo["terminal_feature_set"],
                    "terminal_threshold": terminal_threshold,
                    "gateway_model": combo["gateway_model"],
                    "gateway_feature_set": combo["gateway_feature_set"],
                    "gateway_confidence_threshold": gateway_threshold,
                    "skipped_reason": reason,
                }
            )
    return rows


def _lower_is_better_score(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    min_value = numeric.min(skipna=True)
    max_value = numeric.max(skipna=True)
    if pd.isna(min_value) or pd.isna(max_value):
        return pd.Series(np.nan, index=values.index)
    if max_value == min_value:
        return pd.Series(1.0, index=values.index)
    return 1.0 - (numeric - min_value) / (max_value - min_value)


def _higher_is_better_score(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    min_value = numeric.min(skipna=True)
    max_value = numeric.max(skipna=True)
    if pd.isna(min_value) or pd.isna(max_value):
        return pd.Series(np.nan, index=values.index)
    if max_value == min_value:
        return pd.Series(1.0, index=values.index)
    return (numeric - min_value) / (max_value - min_value)


def add_cascade_score(df: pd.DataFrame) -> pd.DataFrame:
    scored = df.copy()
    valid = scored["skipped_reason"].fillna("").eq("")
    scored["cascade_score"] = np.nan
    if valid.any():
        subset = scored.loc[valid]
        scored.loc[valid, "cascade_score"] = (
            0.45 * _lower_is_better_score(subset["missed_attack_rate"])
            + 0.25 * _lower_is_better_score(subset["cloud_escalation_ratio"])
            + 0.20 * _higher_is_better_score(subset["edge_action_macro_f1_on_resolved"])
            + 0.10
            * _lower_is_better_score(subset["estimated_total_local_inference_time_per_1000_samples_ms"])
        )
    return scored


def run_combo(
    combo: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_binary: pd.Series,
    y_train_actions: pd.Series,
    y_test_binary: pd.Series,
    y_test_actions: pd.Series,
    terminal_thresholds: list[float],
    gateway_thresholds: list[float],
    random_state: int,
) -> list[dict]:
    print(
        f"Running {combo['cascade_id']}: terminal={combo['terminal_model']} "
        f"{combo['terminal_feature_set']}, gateway={combo['gateway_model']} {combo['gateway_feature_set']}."
    )
    try:
        terminal_path = _ensure_model(
            "terminal",
            combo["terminal_model"],
            combo["terminal_feature_set"],
            X_train,
            X_test,
            y_train_binary,
            y_train_actions,
            random_state,
        )
        gateway_path = _ensure_model(
            "gateway",
            combo["gateway_model"],
            combo["gateway_feature_set"],
            X_train,
            X_test,
            y_train_binary,
            y_train_actions,
            random_state,
        )
        terminal_model = load_joblib_model(terminal_path)
        gateway_model = load_joblib_model(gateway_path)
        _, X_test_terminal, _ = apply_feature_set(X_train, X_test, "terminal", combo["terminal_feature_set"])
        _, X_test_gateway, _ = apply_feature_set(X_train, X_test, "gateway", combo["gateway_feature_set"])
    except Exception as exc:
        reason = str(exc)
        print(f"Skipping {combo['cascade_id']}: {reason}")
        return _blank_skip_rows(combo, terminal_thresholds, gateway_thresholds, reason)

    total = len(y_test_binary)
    true_attack_mask = y_test_binary.to_numpy() == "Attack"
    true_benign_mask = y_test_binary.to_numpy() == "Benign"

    start = time.perf_counter()
    terminal_attack_scores = get_attack_scores(terminal_model, X_test_terminal)
    terminal_inference_sec = time.perf_counter() - start
    terminal_per_1000 = _safe_div(terminal_inference_sec * 1000.0, total) * 1000.0

    rows = []
    for terminal_threshold in terminal_thresholds:
        terminal_pred = predict_with_threshold(terminal_attack_scores, terminal_threshold)
        terminal_alert_mask = terminal_pred == "Attack"
        terminal_pass_mask = ~terminal_alert_mask
        terminal_alert_count = int(terminal_alert_mask.sum())
        terminal_pass_count = int(terminal_pass_mask.sum())
        missed_attack_count = int((terminal_pass_mask & true_attack_mask).sum())
        terminal_false_alarm_count = int((terminal_alert_mask & true_benign_mask).sum())

        alerted_X = X_test_gateway.loc[terminal_alert_mask]
        start = time.perf_counter()
        gateway_pred_alerted, gateway_conf_alerted = predict_actions_and_confidence(gateway_model, alerted_X)
        gateway_inference_sec = time.perf_counter() - start
        gateway_per_1000_alerted = _safe_div(gateway_inference_sec * 1000.0, terminal_alert_count) * 1000.0
        alerted_indices = np.flatnonzero(terminal_alert_mask)

        for gateway_threshold in gateway_thresholds:
            final_local_actions = np.full(total, "Cloud_Review", dtype=object)
            final_local_actions[terminal_pass_mask] = "Allow"
            cloud_alert_mask = gateway_conf_alerted < gateway_threshold
            edge_alert_indices = alerted_indices[~cloud_alert_mask]
            if len(edge_alert_indices) > 0:
                final_local_actions[edge_alert_indices] = gateway_pred_alerted[~cloud_alert_mask]

            cloud_escalation_count = int(cloud_alert_mask.sum())
            edge_resolved_mask = final_local_actions != "Cloud_Review"
            edge_resolved_count = int(edge_resolved_mask.sum())
            edge_metrics = _edge_action_metrics(
                y_test_actions[edge_resolved_mask],
                final_local_actions[edge_resolved_mask],
            )
            estimated_total_local_time = terminal_per_1000 + gateway_per_1000_alerted * _safe_div(
                terminal_alert_count,
                total,
            )

            rows.append(
                {
                    "cascade_id": combo["cascade_id"],
                    "terminal_model": combo["terminal_model"],
                    "terminal_feature_set": combo["terminal_feature_set"],
                    "terminal_threshold": terminal_threshold,
                    "gateway_model": combo["gateway_model"],
                    "gateway_feature_set": combo["gateway_feature_set"],
                    "gateway_confidence_threshold": gateway_threshold,
                    "total_test_samples": total,
                    "true_benign_samples": int(true_benign_mask.sum()),
                    "true_attack_samples": int(true_attack_mask.sum()),
                    "terminal_pass_count": terminal_pass_count,
                    "terminal_alert_count": terminal_alert_count,
                    "terminal_attack_recall": _safe_div(
                        int((terminal_alert_mask & true_attack_mask).sum()),
                        int(true_attack_mask.sum()),
                    ),
                    "terminal_false_alarm_rate": _safe_div(
                        terminal_false_alarm_count,
                        int(true_benign_mask.sum()),
                    ),
                    "missed_attack_count": missed_attack_count,
                    "missed_attack_rate": _safe_div(missed_attack_count, int(true_attack_mask.sum())),
                    "gateway_workload_ratio": _safe_div(terminal_alert_count, total),
                    "gateway_handled_count": terminal_alert_count,
                    "cloud_escalation_count": cloud_escalation_count,
                    "cloud_escalation_ratio": _safe_div(cloud_escalation_count, total),
                    "edge_resolved_count": edge_resolved_count,
                    "edge_resolved_ratio": _safe_div(edge_resolved_count, total),
                    **edge_metrics,
                    "terminal_model_size_kb": model_size_kb(terminal_path),
                    "gateway_model_size_kb": model_size_kb(gateway_path),
                    "average_terminal_inference_time_per_1000_ms": terminal_per_1000,
                    "average_gateway_inference_time_per_1000_alerted_ms": gateway_per_1000_alerted,
                    "estimated_total_local_inference_time_per_1000_samples_ms": estimated_total_local_time,
                    "skipped_reason": "",
                    "combo_description": combo["description"],
                }
            )
    return rows


def save_summary_tables(metrics: pd.DataFrame) -> None:
    valid = metrics[metrics["skipped_reason"].fillna("").eq("")].copy()
    if valid.empty:
        print("No valid cascade rows; summary tables contain skipped rows only.")
        metrics.to_csv(CASCADE_TABLES_DIR / "cascade_summary_by_combo.csv", index=False)
        return

    summary_rows = []
    for cascade_id, group in valid.groupby("cascade_id", sort=False):
        best_score = group.sort_values("cascade_score", ascending=False).iloc[0]
        min_missed = group.sort_values(["missed_attack_rate", "cloud_escalation_ratio"]).iloc[0]
        min_cloud = group.sort_values(["cloud_escalation_ratio", "missed_attack_rate"]).iloc[0]
        max_edge_f1 = group.sort_values("edge_action_macro_f1_on_resolved", ascending=False).iloc[0]
        summary_rows.append(
            {
                "cascade_id": cascade_id,
                "terminal_model": best_score["terminal_model"],
                "terminal_feature_set": best_score["terminal_feature_set"],
                "gateway_model": best_score["gateway_model"],
                "gateway_feature_set": best_score["gateway_feature_set"],
                "min_missed_attack_rate": min_missed["missed_attack_rate"],
                "threshold_at_min_missed": min_missed["terminal_threshold"],
                "min_cloud_escalation_ratio": min_cloud["cloud_escalation_ratio"],
                "gateway_threshold_at_min_cloud": min_cloud["gateway_confidence_threshold"],
                "max_edge_action_macro_f1_on_resolved": max_edge_f1["edge_action_macro_f1_on_resolved"],
                "best_cascade_score": best_score["cascade_score"],
                "best_terminal_threshold": best_score["terminal_threshold"],
                "best_gateway_confidence_threshold": best_score["gateway_confidence_threshold"],
                "description": best_score["combo_description"],
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = CASCADE_TABLES_DIR / "cascade_summary_by_combo.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved combo summary: {summary_path}")

    numeric_cols = [
        "missed_attack_rate",
        "gateway_workload_ratio",
        "cloud_escalation_ratio",
        "edge_resolved_ratio",
        "edge_action_macro_f1_on_resolved",
        "estimated_total_local_inference_time_per_1000_samples_ms",
        "cascade_score",
    ]
    mean_metrics = (
        valid.groupby(
            [
                "cascade_id",
                "terminal_model",
                "terminal_feature_set",
                "gateway_model",
                "gateway_feature_set",
            ],
            as_index=False,
        )[numeric_cols]
        .mean()
        .sort_values("cascade_id")
    )
    mean_path = CASCADE_TABLES_DIR / "cascade_combo_mean_metrics.csv"
    mean_metrics.to_csv(mean_path, index=False)
    print(f"Saved combo mean metrics: {mean_path}")

    best_parts = []
    best_parts.append(
        valid.sort_values(["missed_attack_rate", "cloud_escalation_ratio"]).head(10).assign(
            selection_category="lowest_missed_attack_rate_top10"
        )
    )
    safe_low_cloud = valid[valid["missed_attack_rate"] <= 0.05].sort_values(
        ["cloud_escalation_ratio", "missed_attack_rate", "edge_action_macro_f1_on_resolved"],
        ascending=[True, True, False],
    )
    if not safe_low_cloud.empty:
        best_parts.append(safe_low_cloud.assign(selection_category="low_cloud_with_missed_attack_rate_le_0_05"))
    best_parts.append(
        valid.sort_values("edge_action_macro_f1_on_resolved", ascending=False)
        .head(10)
        .assign(selection_category="highest_edge_action_macro_f1_top10")
    )
    best_parts.append(
        valid.sort_values("cascade_score", ascending=False)
        .head(10)
        .assign(selection_category="highest_cascade_score_top10")
    )
    best = pd.concat(best_parts, ignore_index=True)
    best_path = CASCADE_TABLES_DIR / "cascade_best_configs_extended.csv"
    best.to_csv(best_path, index=False)
    print(f"Saved extended best configs: {best_path}")


def _plot_combo_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    markers = ["o", "s", "^", "D", "P", "X"]
    for idx, (cascade_id, group) in enumerate(df.groupby("cascade_id", sort=False)):
        ax.scatter(
            group[x],
            group[y],
            marker=markers[idx % len(markers)],
            alpha=0.75,
            label=cascade_id,
            edgecolor="black",
            linewidth=0.4,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Cascade combo")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")


def save_plots(metrics: pd.DataFrame) -> None:
    valid = metrics[metrics["skipped_reason"].fillna("").eq("")].copy()
    if valid.empty:
        print("No valid cascade rows; skipping plots.")
        return

    _plot_combo_scatter(
        valid,
        "cloud_escalation_ratio",
        "missed_attack_rate",
        CASCADE_FIGURES_DIR / "cascade_combo_missed_attack_vs_cloud_ratio.png",
        "Cascade Missed Attack Risk vs Cloud Escalation",
        "Cloud escalation ratio",
        "Missed attack rate",
    )
    _plot_combo_scatter(
        valid,
        "gateway_workload_ratio",
        "missed_attack_rate",
        CASCADE_FIGURES_DIR / "cascade_combo_gateway_workload_vs_missed_attack.png",
        "Gateway Workload vs Missed Attack Risk",
        "Gateway workload ratio",
        "Missed attack rate",
    )
    _plot_combo_scatter(
        valid,
        "cloud_escalation_ratio",
        "edge_action_macro_f1_on_resolved",
        CASCADE_FIGURES_DIR / "cascade_combo_edge_f1_vs_cloud_ratio.png",
        "Local Response Quality vs Cloud Escalation",
        "Cloud escalation ratio",
        "Edge action Macro F1 on resolved samples",
    )

    main_combo = valid[valid["cascade_id"] == "C2"]
    if not main_combo.empty:
        missed_heatmap = main_combo.pivot_table(
            index="terminal_threshold",
            columns="gateway_confidence_threshold",
            values="missed_attack_rate",
            aggfunc="mean",
        )
        plot_heatmap(
            missed_heatmap,
            CASCADE_FIGURES_DIR / "cascade_heatmap_main_combo_missed_attack.png",
            "C2 Missed Attack Rate Heatmap",
            "Gateway confidence threshold",
            "Terminal attack threshold",
            "Missed attack rate",
        )
        cloud_heatmap = main_combo.pivot_table(
            index="terminal_threshold",
            columns="gateway_confidence_threshold",
            values="cloud_escalation_ratio",
            aggfunc="mean",
        )
        plot_heatmap(
            cloud_heatmap,
            CASCADE_FIGURES_DIR / "cascade_heatmap_main_combo_cloud_ratio.png",
            "C2 Cloud Escalation Ratio Heatmap",
            "Gateway confidence threshold",
            "Terminal attack threshold",
            "Cloud escalation ratio",
        )

    balanced_pool = valid[valid["missed_attack_rate"] <= 0.05]
    if balanced_pool.empty:
        balanced = valid.sort_values("cascade_score", ascending=False).iloc[0]
    else:
        balanced = balanced_pool.sort_values(
            ["cascade_score", "cloud_escalation_ratio"],
            ascending=[False, True],
        ).iloc[0]
    plot_bar_counts(
        labels=["total", "terminal_pass", "terminal_alert", "edge_resolved", "cloud_review"],
        values=[
            balanced["total_test_samples"],
            balanced["terminal_pass_count"],
            balanced["terminal_alert_count"],
            balanced["edge_resolved_count"],
            balanced["cloud_escalation_count"],
        ],
        path=CASCADE_APPENDIX_DIR / "cascade_stage_counts_best_balanced_config.png",
        title=f"Stage Counts for Best Balanced Config ({balanced['cascade_id']})",
        ylabel="Sample count",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cascade threshold experiments.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--terminal-thresholds", default=None)
    parser.add_argument("--gateway-confidence-thresholds", default=None)
    return parser.parse_args()


def run_cascade_experiments(args: argparse.Namespace) -> pd.DataFrame:
    ensure_runtime_dirs()
    terminal_thresholds = _parse_float_list(args.terminal_thresholds, TERMINAL_THRESHOLDS)
    gateway_thresholds = _parse_float_list(args.gateway_confidence_thresholds, GATEWAY_CONFIDENCE_THRESHOLDS)

    print("Loading multiclass10000 data for cascade experiments.")
    X_train, X_test, y_train_raw, y_test_raw, _ = load_multiclass_data()
    y_train_binary = map_to_binary_labels(y_train_raw)
    y_test_binary = map_to_binary_labels(y_test_raw)
    y_train_actions = map_to_response_actions(y_train_raw)
    y_test_actions = map_to_response_actions(y_test_raw)

    all_rows = []
    for combo in CASCADE_COMBOS:
        all_rows.extend(
            run_combo(
                combo,
                X_train,
                X_test,
                y_train_binary,
                y_train_actions,
                y_test_binary,
                y_test_actions,
                terminal_thresholds,
                gateway_thresholds,
                args.random_state,
            )
        )

    metrics = add_cascade_score(pd.DataFrame(all_rows))
    metrics_path = CASCADE_TABLES_DIR / "cascade_threshold_metrics_extended.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"Saved cascade metrics: {metrics_path}")

    save_summary_tables(metrics)
    save_plots(metrics)
    expected_rows = len(CASCADE_COMBOS) * len(terminal_thresholds) * len(gateway_thresholds)
    print(f"Cascade experiments finished. rows={len(metrics)}, expected_rows={expected_rows}.")
    return metrics


def main() -> None:
    args = parse_args()
    run_cascade_experiments(args)


if __name__ == "__main__":
    main()
