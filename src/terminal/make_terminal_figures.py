from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import (
    TERMINAL_APPENDIX_DIR,
    TERMINAL_REPORT_DIR,
    TERMINAL_TABLES_DIR,
    ensure_runtime_dirs,
)
from src.common.io_utils import print_unique_values, require_file


METRICS_PATH = TERMINAL_TABLES_DIR / "terminal_binary_metrics.csv"
FEATURE_IMPORTANCE_PATH = TERMINAL_TABLES_DIR / "feature_importance_terminal_binary.csv"

LINE_CONFIGS = [
    {"model_candidates": ["logistic_regression"], "feature_set": "top20", "label": "LR top20"},
    {"model_candidates": ["sgd_log_loss", "sgd_classifier", "sgdclassifier", "sgd"], "feature_set": "top5", "label": "SGD top5"},
    {"model_candidates": ["shallow_decision_tree_depth5", "decision_tree_depth5", "sdt5"], "feature_set": "top20", "label": "SDT5 top20"},
    {"model_candidates": ["shallow_decision_tree_depth8", "decision_tree_depth8", "sdt8"], "feature_set": "top20", "label": "SDT8 top20"},
    {"model_candidates": ["small_random_forest", "small_rf", "srf"], "feature_set": "top20", "label": "SRF top20"},
]

REPORT_SCATTER_CONFIGS = [
    {"model_candidates": ["logistic_regression"], "feature_set": "top20", "threshold": 0.10, "label": "LR-t20-0.10"},
    {"model_candidates": ["sgd_log_loss", "sgd_classifier", "sgdclassifier", "sgd"], "feature_set": "top5", "threshold": 0.10, "label": "SGD-t5-0.10"},
    {"model_candidates": ["shallow_decision_tree_depth5", "decision_tree_depth5", "sdt5"], "feature_set": "top20", "threshold": 0.10, "label": "SDT5-t20-0.10"},
    {"model_candidates": ["shallow_decision_tree_depth8", "decision_tree_depth8", "sdt8"], "feature_set": "top20", "threshold": 0.20, "label": "SDT8-t20-0.20"},
    {"model_candidates": ["small_random_forest", "small_rf", "srf"], "feature_set": "top20", "threshold": 0.20, "label": "SRF-t20-0.20"},
    {"model_candidates": ["logistic_regression"], "feature_set": "top5", "threshold": 0.50, "label": "LR-t5-0.50"},
]

REPRESENTATIVE_CONFIGS = REPORT_SCATTER_CONFIGS


def normalize_name(value: str) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def find_model_name(models: list[str], candidates: list[str]) -> str | None:
    normalized = {normalize_name(model): model for model in models}
    for candidate in candidates:
        key = normalize_name(candidate)
        if key in normalized:
            return normalized[key]
    for candidate in candidates:
        key = normalize_name(candidate)
        for model_key, original in normalized.items():
            if key in model_key or model_key in key:
                return original
    return None


def load_metrics() -> pd.DataFrame:
    require_file(
        METRICS_PATH,
        hint="Run: python scripts/02_run_terminal.py --config configs/terminal.yaml",
    )
    df = pd.read_csv(METRICS_PATH)
    numeric_cols = [
        "attack_threshold",
        "recall_attack",
        "missed_attack_rate",
        "false_negative_rate",
        "false_positive_rate",
        "gateway_workload_ratio",
        "model_size_kb",
        "inference_time_per_1000_samples_ms",
        "f1_attack",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "missed_attack_rate" not in df.columns and "false_negative_rate" in df.columns:
        df["missed_attack_rate"] = df["false_negative_rate"]
    required_cols = {
        "model",
        "feature_set",
        "attack_threshold",
        "recall_attack",
        "missed_attack_rate",
        "false_positive_rate",
        "gateway_workload_ratio",
        "model_size_kb",
    }
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"terminal_binary_metrics.csv is missing required columns: {missing}")
    print_unique_values(df, ["model", "feature_set"])
    return df


def plot_terminal_threshold_tradeoff(df: pd.DataFrame) -> Path:
    models = df["model"].astype(str).unique().tolist()
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    plotted = 0

    for config in LINE_CONFIGS:
        model_name = find_model_name(models, config["model_candidates"])
        if model_name is None:
            print(f"Skipping line config; model not found: {config['label']}")
            continue
        subset = df[
            (df["model"].astype(str) == model_name)
            & (df["feature_set"].astype(str) == config["feature_set"])
        ].sort_values("attack_threshold")
        if subset.empty:
            print(f"Skipping line config; no rows for {model_name} {config['feature_set']}")
            continue
        axes[0].plot(subset["attack_threshold"], subset["missed_attack_rate"], marker="o", linewidth=1.8, label=config["label"])
        axes[1].plot(subset["attack_threshold"], subset["gateway_workload_ratio"], marker="o", linewidth=1.8, label=config["label"])
        plotted += 1

    if plotted == 0:
        raise ValueError("No representative model configs were found for terminal_threshold_tradeoff.png")

    axes[0].set_ylabel("Miss Rate")
    axes[0].set_title("Terminal Threshold Sensitivity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_xlabel("Attack Threshold")
    axes[1].set_ylabel("GW Load")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, ncol=2)

    for ax in axes:
        ax.set_ylim(bottom=0.0)

    fig.tight_layout()
    path = TERMINAL_REPORT_DIR / "terminal_threshold_tradeoff.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def select_configs(df: pd.DataFrame, configs: list[dict], csv_name: str) -> pd.DataFrame:
    models = df["model"].astype(str).unique().tolist()
    rows = []
    for config in configs:
        model_name = find_model_name(models, config["model_candidates"])
        if model_name is None:
            print(f"Skipping config; model not found: {config['label']}")
            continue
        subset = df[
            (df["model"].astype(str) == model_name)
            & (df["feature_set"].astype(str) == config["feature_set"])
            & (np.isclose(df["attack_threshold"], config["threshold"]))
        ].copy()
        if subset.empty:
            print(
                "Skipping config; no row for "
                f"{model_name} {config['feature_set']} threshold={config['threshold']}"
            )
            continue
        row = subset.iloc[0].copy()
        row["report_label"] = config["label"]
        rows.append(row)

    if not rows:
        raise ValueError("No representative configs were found.")

    selected = pd.DataFrame(rows)
    output_cols = [
        "report_label",
        "model",
        "feature_set",
        "attack_threshold",
        "recall_attack",
        "missed_attack_rate",
        "false_positive_rate",
        "gateway_workload_ratio",
        "f1_attack",
        "model_size_kb",
        "inference_time_per_1000_samples_ms",
    ]
    output_cols = [col for col in output_cols if col in selected.columns]
    out_path = TERMINAL_TABLES_DIR / csv_name
    selected.loc[:, output_cols].to_csv(out_path, index=False)
    print(f"Saved selected config CSV: {out_path}")
    return selected


def plot_terminal_tradeoff_scatter(selected: pd.DataFrame) -> Path:
    sizes = pd.to_numeric(selected["model_size_kb"], errors="coerce").fillna(1.0)
    bubble_sizes = 80 + 520 * (np.log1p(sizes) / np.log1p(sizes.max()))

    fig, ax = plt.subplots(figsize=(8.6, 6))
    ax.scatter(
        selected["gateway_workload_ratio"],
        selected["missed_attack_rate"],
        s=bubble_sizes,
        alpha=0.7,
        color="#4472C4",
        edgecolor="black",
        linewidth=0.7,
    )
    selected = selected.reset_index(drop=True).copy()
    selected["plot_id"] = np.arange(1, len(selected) + 1)
    number_offsets = {
        "LR-t20-0.10": (18, 42),
        "SGD-t5-0.10": (-42, 56),
        "SDT5-t20-0.10": (0, 58),
        "SDT8-t20-0.20": (-22, -42),
        "SRF-t20-0.20": (44, 20),
        "LR-t5-0.50": (-34, 38),
    }
    for _, row in selected.iterrows():
        offset = number_offsets.get(row["report_label"], (22, 28))
        ax.annotate(
            str(int(row["plot_id"])),
            xy=(row["gateway_workload_ratio"], row["missed_attack_rate"]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "#333333", "alpha": 0.98},
            arrowprops={
                "arrowstyle": "-",
                "color": "#444444",
                "lw": 0.9,
                "shrinkA": 3,
                "shrinkB": 5,
                "connectionstyle": "arc3,rad=0.0",
            },
        )

    ax.set_xlabel("GW Load")
    ax.set_ylabel("Miss Rate")
    ax.set_title("Terminal Deployment Trade-off")
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(0, 0.5)
    ax.grid(True, alpha=0.3)

    legend_lines = []
    for _, row in selected.iterrows():
        legend_lines.append(
            f"{int(row['plot_id'])}. {row['report_label']}  "
            f"Miss={row['missed_attack_rate']:.3f}, GW={row['gateway_workload_ratio']:.3f}"
        )
    ax.text(
        0.98,
        0.98,
        "\n".join(legend_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        multialignment="left",
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#777777", "alpha": 0.96},
    )

    fig.tight_layout()
    path = TERMINAL_REPORT_DIR / "terminal_tradeoff_scatter.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def model_group(model_name: str) -> str:
    name = normalize_name(model_name)
    if "logistic" in name:
        return "LR"
    if "sgd" in name:
        return "SGD"
    if "naive" in name or "bayes" in name:
        return "GNB"
    if "shallow_decision_tree" in name:
        return "Shallow DT"
    if name == "decision_tree":
        return "DT"
    if "small_random_forest" in name:
        return "Small RF"
    return "Other"


def plot_appendix_threshold_metrics(df: pd.DataFrame) -> Path:
    models = df["model"].astype(str).unique().tolist()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    axes = axes.ravel()
    metrics = [
        ("recall_attack", "Attack Recall"),
        ("missed_attack_rate", "Miss Rate"),
        ("false_positive_rate", "FPR"),
        ("gateway_workload_ratio", "GW Load"),
    ]
    plotted = 0

    for config in LINE_CONFIGS:
        model_name = find_model_name(models, config["model_candidates"])
        if model_name is None:
            print(f"Missing model for threshold plot: {config['label']}")
            continue
        subset = df[
            (df["model"].astype(str) == model_name)
            & (df["feature_set"].astype(str) == config["feature_set"])
        ].sort_values("attack_threshold")
        if subset.empty:
            print(f"Missing rows for threshold plot: {model_name} {config['feature_set']}")
            continue
        for ax, (metric, label) in zip(axes, metrics):
            ax.plot(subset["attack_threshold"], subset[metric], marker="o", linewidth=1.6, label=config["label"])
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
        plotted += 1

    if plotted == 0:
        raise ValueError("No representative configs were found for threshold metrics figure.")

    for ax in axes:
        ax.set_xlabel("Attack Threshold")
        ax.set_ylim(bottom=0.0)
    fig.suptitle("Terminal Threshold Metrics.", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    path = TERMINAL_APPENDIX_DIR / "terminal_appendix_threshold_metrics.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def plot_appendix_all_configs_scatter(df: pd.DataFrame) -> Path:
    colors = {
        "LR": "#4472C4",
        "SGD": "#ED7D31",
        "GNB": "#A5A5A5",
        "Shallow DT": "#FFC000",
        "DT": "#70AD47",
        "Small RF": "#5B9BD5",
        "Other": "#8064A2",
    }
    plot_df = df.copy()
    plot_df["model_group"] = plot_df["model"].map(model_group)
    sizes = pd.to_numeric(plot_df["model_size_kb"], errors="coerce").fillna(1.0)
    plot_df["bubble_size"] = 25 + 210 * (np.log1p(sizes) / np.log1p(sizes.max()))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for group, group_df in plot_df.groupby("model_group", sort=False):
        ax.scatter(
            group_df["gateway_workload_ratio"],
            group_df["missed_attack_rate"],
            s=group_df["bubble_size"],
            color=colors.get(group, "#8064A2"),
            alpha=0.62,
            edgecolor="black",
            linewidth=0.3,
            label=group,
        )
    ax.set_xlabel("GW Load")
    ax.set_ylabel("Miss Rate")
    ax.set_title("All Terminal Configurations.")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model", fontsize=9)
    fig.tight_layout()
    path = TERMINAL_APPENDIX_DIR / "terminal_appendix_all_configs_scatter.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def _add_bar_labels(ax, bars, values, fmt="{:.3f}") -> None:
    for bar, value in zip(bars, values):
        if pd.isna(value):
            continue
        ax.annotate(
            fmt.format(value),
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def plot_appendix_representative_metrics_bar(selected: pd.DataFrame) -> Path:
    metrics = [
        ("recall_attack", "Attack Recall"),
        ("missed_attack_rate", "Miss Rate"),
        ("false_positive_rate", "FPR"),
        ("gateway_workload_ratio", "GW Load"),
    ]
    labels = selected["report_label"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.ravel()
    for ax, (metric, title) in zip(axes, metrics):
        values = pd.to_numeric(selected[metric], errors="coerce")
        bars = ax.bar(x, values, color="#4472C4")
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        _add_bar_labels(ax, bars, values)

    fig.suptitle("Representative Terminal Configurations: Key Metrics.", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = TERMINAL_APPENDIX_DIR / "terminal_appendix_representative_metrics_bar.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def plot_appendix_representative_cost_bar(selected: pd.DataFrame) -> Path:
    labels = selected["report_label"].tolist()
    x = np.arange(len(labels))
    size_values = pd.to_numeric(selected["model_size_kb"], errors="coerce")
    time_values = pd.to_numeric(selected["inference_time_per_1000_samples_ms"], errors="coerce")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    bars = axes[0].bar(x, size_values, color="#70AD47")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Size (KB, log scale)")
    axes[0].set_title("Size")
    axes[0].grid(True, axis="y", alpha=0.3)
    _add_bar_labels(axes[0], bars, size_values, fmt="{:.1f}")

    bars = axes[1].bar(x, time_values, color="#ED7D31")
    axes[1].set_ylabel("Infer. Time (ms / 1000)")
    axes[1].set_title("Infer. Time")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1].grid(True, axis="y", alpha=0.3)
    _add_bar_labels(axes[1], bars, time_values, fmt="{:.3f}")

    fig.suptitle("Representative Terminal Configurations: Deployment Cost.", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = TERMINAL_APPENDIX_DIR / "terminal_appendix_representative_cost_bar.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def plot_appendix_feature_importance() -> tuple[Path, Path]:
    require_file(FEATURE_IMPORTANCE_PATH)
    importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    missing = sorted({"feature", "importance"} - set(importance.columns))
    if missing:
        raise ValueError(f"feature_importance_terminal_binary.csv is missing columns: {missing}")
    importance["importance"] = pd.to_numeric(importance["importance"], errors="coerce")
    top = importance.sort_values("importance", ascending=False).head(20).copy()
    top["rank"] = range(1, len(top) + 1)
    csv_path = TERMINAL_TABLES_DIR / "terminal_appendix_feature_importance_top20.csv"
    top.loc[:, ["rank", "feature", "importance"]].to_csv(csv_path, index=False)

    plot_top = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.barh(plot_top["feature"], plot_top["importance"], color="#70AD47")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.set_title("Top20 Feature Importance for Terminal Screening.")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    png_path = TERMINAL_APPENDIX_DIR / "terminal_appendix_feature_importance_top20.png"
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path, csv_path


def main() -> None:
    ensure_runtime_dirs()
    df = load_metrics()
    generated: list[Path] = []

    generated.append(plot_terminal_threshold_tradeoff(df))
    selected_report = select_configs(df, REPORT_SCATTER_CONFIGS, "terminal_selected_configs_for_report.csv")
    generated.append(plot_terminal_tradeoff_scatter(selected_report))

    generated.append(plot_appendix_threshold_metrics(df))
    generated.append(plot_appendix_all_configs_scatter(df))
    selected_appendix = select_configs(df, REPRESENTATIVE_CONFIGS, "terminal_appendix_representative_configs.csv")
    generated.append(plot_appendix_representative_metrics_bar(selected_appendix))
    generated.append(plot_appendix_representative_cost_bar(selected_appendix))
    feature_png, feature_csv = plot_appendix_feature_importance()
    generated.extend([feature_png, feature_csv])

    print("Generated terminal report/appendix files:")
    for path in generated:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
