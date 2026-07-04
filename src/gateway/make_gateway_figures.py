from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import (
    GATEWAY_APPENDIX_DIR,
    GATEWAY_FIGURES_DIR,
    GATEWAY_REPORT_DIR,
    GATEWAY_TABLES_DIR,
    ensure_runtime_dirs,
)
from src.common.io_utils import print_unique_values, require_file


METRICS_PATH = GATEWAY_TABLES_DIR / "gateway_action_metrics.csv"
FEATURE_IMPORTANCE_PATH = GATEWAY_TABLES_DIR / "feature_importance_gateway_action.csv"

ACTION_ORDER = [
    "Allow",
    "Flood_Control",
    "Recon_Block",
    "App_Auth_Protection",
    "Spoofing_Isolation",
]

REPRESENTATIVE_MODELS = [
    {"model_candidates": ["shallow_decision_tree_depth8", "sdt8"], "feature_set": "top20", "label": "SDT8-t20"},
    {"model_candidates": ["decision_tree"], "feature_set": "all", "label": "DT-all"},
    {"model_candidates": ["small_random_forest", "small_rf", "srf"], "feature_set": "all", "label": "SRF-all"},
    {"model_candidates": ["lightgbm_small", "lgbm_small"], "feature_set": "all", "label": "LGBM-small-all"},
    {"model_candidates": ["lightgbm_base", "lgbm_base"], "feature_set": "top20", "label": "LGBM-base-t20"},
    {"model_candidates": ["lightgbm_base", "lgbm_base"], "feature_set": "all", "label": "LGBM-base-all"},
    {"model_candidates": ["random_forest_all_size", "rf_all_size", "random_forest"], "feature_set": "all", "label": "RF-all"},
]

LOW_CONF_CONFIGS = [
    {"model_candidates": ["shallow_decision_tree_depth8", "sdt8"], "feature_set": "top20", "label": "SDT8 top20"},
    {"model_candidates": ["lightgbm_small", "lgbm_small"], "feature_set": "all", "label": "LGBM-small all"},
    {"model_candidates": ["lightgbm_base", "lgbm_base"], "feature_set": "all", "label": "LGBM-base all"},
    {"model_candidates": ["lightgbm_base", "lgbm_base"], "feature_set": "top20", "label": "LGBM-base top20"},
    {"model_candidates": ["random_forest_all_size", "rf_all_size"], "feature_set": "all", "label": "RF all-size all"},
]

CLASS_F1_COMPARE_CONFIGS = [
    {"model_candidates": ["shallow_decision_tree_depth8", "sdt8"], "feature_set": "top20", "label": "SDT8 top20"},
    {"model_candidates": ["lightgbm_small", "lgbm_small"], "feature_set": "all", "label": "LGBM-small all"},
    {"model_candidates": ["lightgbm_base", "lgbm_base"], "feature_set": "all", "label": "LGBM-base all"},
    {"model_candidates": ["random_forest_all_size", "rf_all_size"], "feature_set": "all", "label": "RF all-size all"},
]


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
        hint="Run: python scripts/03_run_gateway.py --config configs/gateway.yaml",
    )
    df = pd.read_csv(METRICS_PATH)
    numeric_cols = [
        "action_accuracy",
        "action_macro_f1",
        "action_weighted_f1",
        "model_size_kb",
        "inference_time_per_1000_samples_ms",
        "low_confidence_ratio_at_0_50",
        "low_confidence_ratio_at_0_60",
        "low_confidence_ratio_at_0_70",
        "low_confidence_ratio_at_0_80",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    required = {
        "model",
        "feature_set",
        "action_accuracy",
        "action_macro_f1",
        "action_weighted_f1",
        "model_size_kb",
        "inference_time_per_1000_samples_ms",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"gateway_action_metrics.csv is missing required columns: {missing}")
    print_unique_values(df, ["model", "feature_set"])
    return df


def select_representative_models(df: pd.DataFrame) -> pd.DataFrame:
    models = df["model"].astype(str).unique().tolist()
    rows = []
    for config in REPRESENTATIVE_MODELS:
        model_name = find_model_name(models, config["model_candidates"])
        if model_name is None:
            print(f"Skipping representative gateway model; model not found: {config['label']}")
            continue
        subset = df[(df["model"].astype(str) == model_name) & (df["feature_set"].astype(str) == config["feature_set"])].copy()
        if subset.empty:
            print(f"Skipping representative gateway model; no row for {model_name} {config['feature_set']}")
            continue
        row = subset.iloc[0].copy()
        row["report_label"] = config["label"]
        rows.append(row)
    if not rows:
        raise ValueError("No representative gateway model rows were found.")
    selected = pd.DataFrame(rows)
    csv_cols = [
        "report_label",
        "model",
        "feature_set",
        "action_accuracy",
        "action_macro_f1",
        "action_weighted_f1",
        "model_size_kb",
        "inference_time_per_1000_samples_ms",
        "low_confidence_ratio_at_0_50",
        "low_confidence_ratio_at_0_70",
    ]
    path = GATEWAY_TABLES_DIR / "gateway_report_representative_models.csv"
    selected.loc[:, csv_cols].to_csv(path, index=False)
    print(f"Saved representative gateway CSV: {path}")
    return selected


def add_bar_labels(ax, bars, values, fmt="{:.3f}") -> None:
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


def plot_model_comparison(selected: pd.DataFrame) -> Path:
    labels = selected["report_label"].tolist()
    x = np.arange(len(labels))
    macro_f1 = pd.to_numeric(selected["action_macro_f1"], errors="coerce")
    size = pd.to_numeric(selected["model_size_kb"], errors="coerce")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    bars = axes[0].bar(x, macro_f1, color="#4472C4")
    axes[0].set_ylabel("Action Macro F1")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, axis="y", alpha=0.3)
    add_bar_labels(axes[0], bars, macro_f1, "{:.3f}")

    bars = axes[1].bar(x, size, color="#70AD47")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Size (KB, log scale)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right")
    axes[1].grid(True, axis="y", alpha=0.3)
    add_bar_labels(axes[1], bars, size, "{:.1f}")

    fig.suptitle("Gateway Model Comparison", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = GATEWAY_REPORT_DIR / "gateway_report_model_comparison.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def model_group(model_name: str) -> str:
    name = normalize_name(model_name)
    if "logistic" in name or "sgd" in name:
        return "LR/SGD"
    if "lightgbm" in name:
        return "LightGBM"
    if "random_forest" in name:
        return "RF"
    if "tree" in name:
        return "Tree"
    return "Other"


def plot_tradeoff_scatter(df: pd.DataFrame) -> Path:
    colors = {
        "LR/SGD": "#4472C4",
        "Tree": "#70AD47",
        "RF": "#ED7D31",
        "LightGBM": "#A64D79",
        "Other": "#A5A5A5",
    }
    plot_df = df.copy()
    plot_df["group"] = plot_df["model"].map(model_group)
    infer_time = pd.to_numeric(plot_df["inference_time_per_1000_samples_ms"], errors="coerce").fillna(1.0)
    plot_df["bubble_size"] = 45 + 260 * (np.log1p(infer_time) / np.log1p(infer_time.max()))

    fig, ax = plt.subplots(figsize=(9, 6))
    for group, group_df in plot_df.groupby("group", sort=False):
        ax.scatter(
            group_df["model_size_kb"],
            group_df["action_macro_f1"],
            s=group_df["bubble_size"],
            color=colors.get(group, "#A5A5A5"),
            alpha=0.68,
            edgecolor="black",
            linewidth=0.35,
            label=group,
        )

    key_points = [
        ("lightgbm_base", "all", "LGBM-base all", (20, 18)),
        ("lightgbm_base", "top20", "LGBM-base top20", (24, -28)),
        ("lightgbm_small", "all", "LGBM-small all", (-58, 28)),
        ("random_forest_all_size", "all", "RF all-size all", (-78, -22)),
        ("shallow_decision_tree_depth8", "top20", "SDT8 top20", (20, 24)),
    ]
    for model, feature_set, label, offset in key_points:
        subset = plot_df[(plot_df["model"] == model) & (plot_df["feature_set"] == feature_set)]
        if subset.empty:
            print(f"Key point not found for scatter annotation: {label}")
            continue
        row = subset.iloc[0]
        ax.annotate(
            label,
            xy=(row["model_size_kb"], row["action_macro_f1"]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#666666", "alpha": 0.92},
            arrowprops={"arrowstyle": "-", "lw": 0.8, "color": "#555555"},
        )

    ax.set_xscale("log")
    ax.set_xlabel("Size (KB, log scale)")
    ax.set_ylabel("Action Macro F1")
    ax.set_title("Gateway Deployment Trade-off")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model type", fontsize=8)
    fig.tight_layout()
    path = GATEWAY_REPORT_DIR / "gateway_report_tradeoff_scatter.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def classification_report_path(model: str, feature_set: str) -> Path | None:
    expected = GATEWAY_TABLES_DIR / f"gateway_action_classification_report_{model}_{feature_set}.csv"
    if expected.exists():
        return expected
    candidates = sorted(GATEWAY_TABLES_DIR.glob(f"gateway_action_classification_report*{model}*{feature_set}*.csv"))
    if candidates:
        return candidates[0]
    return None


def load_classification_report(model: str, feature_set: str) -> pd.DataFrame | None:
    path = classification_report_path(model, feature_set)
    if path is None:
        print(f"Classification report not found for {model} {feature_set}.")
        return None
    report = pd.read_csv(path)
    if "class" not in report.columns:
        report = report.rename(columns={report.columns[0]: "class"})
    report = report.rename(columns={"f1-score": "f1"})
    needed = {"class", "precision", "recall", "f1", "support"}
    missing = sorted(needed - set(report.columns))
    if missing:
        print(f"Skipping malformed classification report {path}, missing columns: {missing}")
        return None
    return report


def action_rows(report: pd.DataFrame) -> pd.DataFrame:
    rows = report[report["class"].isin(ACTION_ORDER)].copy()
    rows["class"] = pd.Categorical(rows["class"], categories=ACTION_ORDER, ordered=True)
    rows = rows.sort_values("class")
    for col in ["precision", "recall", "f1", "support"]:
        rows[col] = pd.to_numeric(rows[col], errors="coerce")
    return rows


def plot_class_f1_lightgbm_base_all() -> tuple[Path | None, Path | None]:
    report = load_classification_report("lightgbm_base", "all")
    if report is None:
        return None, None
    rows = action_rows(report)
    csv_df = rows.rename(columns={"class": "action"}).loc[:, ["action", "precision", "recall", "f1", "support"]]
    csv_path = GATEWAY_TABLES_DIR / "gateway_report_class_f1_lightgbm_base_all.csv"
    csv_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bars = ax.bar(csv_df["action"], csv_df["f1"], color="#4472C4")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1")
    ax.set_xlabel("Response action")
    ax.set_title("Class-wise F1 of LightGBM-base all", pad=18)
    ax.grid(True, axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    add_bar_labels(ax, bars, csv_df["f1"], "{:.3f}")
    fig.tight_layout()
    png_path = GATEWAY_REPORT_DIR / "gateway_report_class_f1_lightgbm_base_all.png"
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path, csv_path


def plot_macro_f1_heatmap(df: pd.DataFrame) -> Path:
    feature_order = ["top10", "top20", "all"]
    model_order = list(df["model"].drop_duplicates())
    matrix = df.pivot_table(index="model", columns="feature_set", values="action_macro_f1", aggfunc="mean")
    matrix = matrix.reindex(index=model_order, columns=feature_order)

    fig, ax = plt.subplots(figsize=(7.5, max(5, 0.45 * len(matrix.index))))
    im = ax.imshow(matrix.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel("Feature set")
    ax.set_ylabel("Model")
    ax.set_title("Gateway Action Macro F1 Heatmap")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            if not pd.isna(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Action Macro F1")
    fig.tight_layout()
    path = GATEWAY_APPENDIX_DIR / "gateway_appendix_macro_f1_heatmap.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def select_row(df: pd.DataFrame, config: dict) -> pd.Series | None:
    model_name = find_model_name(df["model"].astype(str).unique().tolist(), config["model_candidates"])
    if model_name is None:
        print(f"Model not found: {config['label']}")
        return None
    subset = df[(df["model"] == model_name) & (df["feature_set"] == config["feature_set"])]
    if subset.empty:
        print(f"Rows not found: {model_name} {config['feature_set']}")
        return None
    return subset.iloc[0]


def plot_low_confidence_curves(df: pd.DataFrame) -> Path:
    thresholds = [0.50, 0.60, 0.70, 0.80]
    cols = [
        "low_confidence_ratio_at_0_50",
        "low_confidence_ratio_at_0_60",
        "low_confidence_ratio_at_0_70",
        "low_confidence_ratio_at_0_80",
    ]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    plotted = 0
    for config in LOW_CONF_CONFIGS:
        row = select_row(df, config)
        if row is None:
            continue
        values = [row[col] for col in cols if col in row.index]
        ax.plot(thresholds[: len(values)], values, marker="o", linewidth=1.8, label=config["label"])
        plotted += 1
    if plotted == 0:
        raise ValueError("No low-confidence curve rows were found.")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Low-Conf. Ratio")
    ax.set_title("Gateway Low-Confidence Ratio Curves")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = GATEWAY_APPENDIX_DIR / "gateway_appendix_low_confidence_curves.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def copy_confusion_lightgbm_base_all() -> Path | None:
    expected = GATEWAY_FIGURES_DIR / "gateway_confusion_lightgbm_base_all.png"
    if expected.exists():
        target = GATEWAY_APPENDIX_DIR / "gateway_appendix_confusion_lightgbm_base_all.png"
        shutil.copy2(expected, target)
        return target
    candidates = sorted(GATEWAY_FIGURES_DIR.glob("*confusion*lightgbm_base*all*.png"))
    if candidates:
        target = GATEWAY_APPENDIX_DIR / "gateway_appendix_confusion_lightgbm_base_all.png"
        shutil.copy2(candidates[0], target)
        return target
    print("No existing LightGBM-base all confusion matrix PNG was found; skipping A3.")
    return None


def plot_class_f1_compare_models() -> Path | None:
    reports = []
    for config in CLASS_F1_COMPARE_CONFIGS:
        report = None
        for candidate in config["model_candidates"]:
            report = load_classification_report(normalize_name(candidate), config["feature_set"])
            if report is not None:
                break
        if report is None:
            print(f"Skipping class-F1 comparison model: {config['label']}")
            continue
        rows = action_rows(report)
        rows["label"] = config["label"]
        reports.append(rows.loc[:, ["class", "f1", "label"]])

    if not reports:
        print("No classification reports found for class-F1 comparison; skipping A4.")
        return None

    compare = pd.concat(reports, ignore_index=True)
    labels = compare["label"].drop_duplicates().tolist()
    x = np.arange(len(ACTION_ORDER))
    width = min(0.8 / len(labels), 0.22)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    for idx, label in enumerate(labels):
        sub = compare[compare["label"] == label].set_index("class").reindex(ACTION_ORDER)
        positions = x + (idx - (len(labels) - 1) / 2) * width
        ax.bar(positions, sub["f1"], width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(ACTION_ORDER, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_xlabel("Response action")
    ax.set_title("Class-wise F1 Comparison of Gateway Models")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = GATEWAY_APPENDIX_DIR / "gateway_appendix_class_f1_compare_models.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def plot_and_export_feature_importance() -> tuple[Path, Path]:
    require_file(FEATURE_IMPORTANCE_PATH)
    importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    missing = sorted({"feature", "importance"} - set(importance.columns))
    if missing:
        raise ValueError(f"feature_importance_gateway_action.csv is missing columns: {missing}")
    importance["importance"] = pd.to_numeric(importance["importance"], errors="coerce")
    top = importance.sort_values("importance", ascending=False).head(20).copy()
    top["rank"] = range(1, len(top) + 1)
    csv_path = GATEWAY_TABLES_DIR / "gateway_appendix_feature_importance_top20.csv"
    top.loc[:, ["rank", "feature", "importance"]].to_csv(csv_path, index=False)

    plot_top = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.barh(plot_top["feature"], plot_top["importance"], color="#70AD47")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.set_title("Top20 Feature Importance for Gateway Action Classification")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    png_path = GATEWAY_APPENDIX_DIR / "gateway_appendix_feature_importance_top20.png"
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path, csv_path


def main() -> None:
    ensure_runtime_dirs()
    metrics = load_metrics()
    generated: list[Path] = []

    representative = select_representative_models(metrics)
    generated.append(plot_model_comparison(representative))
    generated.append(plot_tradeoff_scatter(metrics))
    class_f1_png, class_f1_csv = plot_class_f1_lightgbm_base_all()
    if class_f1_png:
        generated.append(class_f1_png)
    if class_f1_csv:
        generated.append(class_f1_csv)

    generated.append(plot_macro_f1_heatmap(metrics))
    generated.append(plot_low_confidence_curves(metrics))
    confusion_copy = copy_confusion_lightgbm_base_all()
    if confusion_copy:
        generated.append(confusion_copy)
    class_compare = plot_class_f1_compare_models()
    if class_compare:
        generated.append(class_compare)
    feature_png, feature_csv = plot_and_export_feature_importance()
    generated.extend([feature_png, feature_csv])
    generated.append(GATEWAY_TABLES_DIR / "gateway_report_representative_models.csv")

    print("Generated gateway report/appendix files:")
    for path in generated:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
