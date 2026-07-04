from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import CASCADE_APPENDIX_DIR, CASCADE_REPORT_DIR, CASCADE_TABLES_DIR, ensure_runtime_dirs
from src.common.io_utils import print_unique_values, require_file


METRICS_PATH = CASCADE_TABLES_DIR / "cascade_threshold_metrics_extended.csv"
BEST_CONFIGS_PATH = CASCADE_TABLES_DIR / "cascade_best_configs_extended.csv"
COMBO_MEAN_PATH = CASCADE_TABLES_DIR / "cascade_combo_mean_metrics.csv"

COMBO_LABELS = {
    "C1": "C1: LR-t20 + LGBM-all",
    "C2": "C2: SDT5-t20 + LGBM-all",
    "C3": "C3: SDT8-t20 + LGBM-all",
    "C4": "C4: SRF-t20 + LGBM-all",
    "C5": "C5: SDT5-t20 + SDT8-t20",
    "C6": "C6: SDT5-t20 + LGBM-t20",
}

COMBO_TUPLES = {
    ("logistic_regression", "top20", "lightgbm_base", "all"): "C1",
    ("shallow_decision_tree_depth5", "top20", "lightgbm_base", "all"): "C2",
    ("shallow_decision_tree_depth8", "top20", "lightgbm_base", "all"): "C3",
    ("small_random_forest", "top20", "lightgbm_base", "all"): "C4",
    ("shallow_decision_tree_depth5", "top20", "shallow_decision_tree_depth8", "top20"): "C5",
    ("shallow_decision_tree_depth5", "top20", "lightgbm_base", "top20"): "C6",
}

REPRESENTATIVE_CONFIGS = [
    ("C2", 0.05, 0.50, "C2-0.05"),
    ("C2", 0.10, 0.50, "C2-0.10"),
    ("C3", 0.10, 0.50, "C3-0.10"),
    ("C3", 0.20, 0.50, "C3-0.20"),
    ("C4", 0.20, 0.50, "C4-0.20"),
    ("C5", 0.10, 0.50, "C5-0.10"),
    ("C6", 0.10, 0.50, "C6-0.10"),
]

ANNOTATION_CONFIGS = [
    ("C2", 0.05, 0.50, "C2 safety"),
    ("C2", 0.10, 0.50, "C2 balanced"),
    ("C3", 0.10, 0.50, "C3 balanced+"),
    ("C4", 0.20, 0.50, "C4 terminal max"),
    ("C5", 0.10, 0.50, "C5 light GW"),
    ("C6", 0.10, 0.50, "C6 top20 GW"),
]

KEY_STAGE_CONFIGS = [
    ("C2", 0.05, 0.50, "C2-0.05"),
    ("C2", 0.10, 0.50, "C2-0.10"),
    ("C3", 0.10, 0.50, "C3-0.10"),
    ("C4", 0.20, 0.50, "C4-0.20"),
]


def resolve_metrics_path() -> Path:
    if METRICS_PATH.exists():
        return METRICS_PATH
    candidates = sorted(CASCADE_TABLES_DIR.glob("*cascade*extended*metrics*.csv"))
    if candidates:
        print(f"Using discovered cascade metrics file: {candidates[0]}")
        return candidates[0]
    require_file(
        METRICS_PATH,
        hint="Run: python scripts/04_run_cascade.py --config configs/cascade.yaml",
    )
    return METRICS_PATH


def infer_cascade_id(row: pd.Series) -> str | None:
    key = (
        str(row["terminal_model"]),
        str(row["terminal_feature_set"]),
        str(row["gateway_model"]),
        str(row["gateway_feature_set"]),
    )
    return COMBO_TUPLES.get(key)


def load_metrics() -> pd.DataFrame:
    path = resolve_metrics_path()
    df = pd.read_csv(path)
    if "skipped_reason" in df.columns:
        df = df[df["skipped_reason"].fillna("").astype(str).eq("")].copy()
    if "cascade_id" not in df.columns:
        required_for_infer = {"terminal_model", "terminal_feature_set", "gateway_model", "gateway_feature_set"}
        missing = sorted(required_for_infer - set(df.columns))
        if missing:
            raise ValueError(f"Cannot infer cascade_id because columns are missing: {missing}")
        df["cascade_id"] = df.apply(infer_cascade_id, axis=1)
        if df["cascade_id"].isna().any():
            print_unique_values(df, ["terminal_model", "terminal_feature_set", "gateway_model", "gateway_feature_set"])
            raise ValueError("Some cascade rows could not be mapped to C1-C6.")

    numeric_cols = [
        "terminal_threshold",
        "gateway_confidence_threshold",
        "missed_attack_rate",
        "gateway_workload_ratio",
        "cloud_escalation_ratio",
        "edge_action_macro_f1_on_resolved",
        "estimated_total_local_inference_time_per_1000_samples_ms",
        "total_test_samples",
        "terminal_pass_count",
        "terminal_alert_count",
        "edge_resolved_count",
        "cloud_escalation_count",
        "cascade_score",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    required = {
        "cascade_id",
        "terminal_model",
        "terminal_feature_set",
        "terminal_threshold",
        "gateway_model",
        "gateway_feature_set",
        "gateway_confidence_threshold",
        "missed_attack_rate",
        "gateway_workload_ratio",
        "cloud_escalation_ratio",
        "edge_action_macro_f1_on_resolved",
        "estimated_total_local_inference_time_per_1000_samples_ms",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cascade metrics CSV is missing required columns: {missing}")

    print_unique_values(df, ["terminal_model", "terminal_feature_set", "gateway_model", "gateway_feature_set"])
    return df


def select_config(df: pd.DataFrame, combo: str, terminal_threshold: float, gateway_threshold: float) -> pd.Series | None:
    subset = df[
        (df["cascade_id"].astype(str) == combo)
        & np.isclose(df["terminal_threshold"], terminal_threshold)
        & np.isclose(df["gateway_confidence_threshold"], gateway_threshold)
    ]
    if subset.empty:
        print(f"Config not found: {combo}, terminal={terminal_threshold}, gateway={gateway_threshold}")
        return None
    return subset.iloc[0]


def axis_limit(values: pd.Series, minimum: float = 0.0) -> tuple[float, float]:
    max_value = pd.to_numeric(values, errors="coerce").max()
    if pd.isna(max_value):
        return minimum, 1.0
    if max_value <= 0.35:
        return minimum, min(1.0, max_value * 1.25 + 0.02)
    return minimum, min(1.0, max_value * 1.08 + 0.02)


def combo_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    annotate: bool = False,
) -> Path:
    markers = ["o", "s", "^", "D", "P", "X"]
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#A64D79", "#FFC000", "#5B9BD5"]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for idx, combo in enumerate(sorted(df["cascade_id"].astype(str).unique())):
        group = df[df["cascade_id"].astype(str) == combo]
        ax.scatter(
            group[x_col],
            group[y_col],
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            alpha=0.74,
            edgecolor="black",
            linewidth=0.35,
            label=combo,
        )

    if annotate:
        offsets = {
            "C2 safety": (34, 25),
            "C2 balanced": (42, -26),
            "C3 balanced+": (-56, 28),
            "C4 terminal max": (-64, -28),
            "C5 light GW": (30, 42),
            "C6 top20 GW": (-58, -42),
        }
        for combo, terminal_threshold, gateway_threshold, label in ANNOTATION_CONFIGS:
            row = select_config(df, combo, terminal_threshold, gateway_threshold)
            if row is None:
                continue
            ax.annotate(
                label,
                xy=(row[x_col], row[y_col]),
                xytext=offsets.get(label, (30, 25)),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#666666", "alpha": 0.92},
                arrowprops={"arrowstyle": "-", "lw": 0.8, "color": "#555555"},
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(*axis_limit(df[x_col]))
    ax.set_ylim(*axis_limit(df[y_col]))
    ax.grid(True, alpha=0.3)
    ax.legend(title="Combo", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def heatmap(ax, data: pd.DataFrame, value_col: str, title: str, cmap: str = "YlGnBu", vmin: float = 0.0, vmax: float = 1.0):
    matrix = data.pivot_table(
        index="terminal_threshold",
        columns="gateway_confidence_threshold",
        values=value_col,
        aggfunc="mean",
    ).sort_index()
    matrix = matrix.reindex(sorted(matrix.columns), axis=1)
    im = ax.imshow(matrix.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels([f"{x:.2f}" for x in matrix.columns])
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([f"{y:.2f}" for y in matrix.index])
    ax.set_xlabel("Gateway Confidence")
    ax.set_ylabel("Terminal Threshold")
    ax.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            if not pd.isna(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8)
    return im


def plot_c2_report_heatmaps(df: pd.DataFrame) -> Path:
    c2 = df[df["cascade_id"].astype(str) == "C2"]
    if c2.empty:
        raise ValueError("C2 rows not found for report heatmaps.")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
    im1 = heatmap(axes[0], c2, "missed_attack_rate", "Miss Rate", cmap="YlOrRd")
    im2 = heatmap(axes[1], c2, "cloud_escalation_ratio", "Cloud Ratio", cmap="YlGnBu")
    fig.colorbar(im1, ax=axes[0], fraction=0.046)
    fig.colorbar(im2, ax=axes[1], fraction=0.046)
    fig.suptitle("C2 Threshold Heatmaps.", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = CASCADE_REPORT_DIR / "cascade_report_c2_heatmaps.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def select_representative_configs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for combo, terminal_threshold, gateway_threshold, label in REPRESENTATIVE_CONFIGS:
        row = select_config(df, combo, terminal_threshold, gateway_threshold)
        if row is None:
            continue
        row = row.copy()
        row["combo"] = label
        rows.append(row)
    if not rows:
        raise ValueError("No representative cascade configs were found.")
    selected = pd.DataFrame(rows)
    output_cols = [
        "combo",
        "terminal_model",
        "terminal_feature_set",
        "terminal_threshold",
        "gateway_model",
        "gateway_feature_set",
        "gateway_confidence_threshold",
        "missed_attack_rate",
        "gateway_workload_ratio",
        "cloud_escalation_ratio",
        "edge_action_macro_f1_on_resolved",
        "estimated_total_local_inference_time_per_1000_samples_ms",
    ]
    path = CASCADE_TABLES_DIR / "cascade_report_representative_configs.csv"
    selected.loc[:, output_cols].to_csv(path, index=False)
    print(f"Saved representative cascade CSV: {path}")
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


def plot_representative_configs_bar(selected: pd.DataFrame) -> Path:
    metrics = [
        ("missed_attack_rate", "Miss Rate"),
        ("gateway_workload_ratio", "GW Load"),
        ("cloud_escalation_ratio", "Cloud Ratio"),
        ("edge_action_macro_f1_on_resolved", "Edge Macro F1"),
    ]
    labels = selected["combo"].tolist()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.ravel()
    for ax, (col, title) in zip(axes, metrics):
        values = pd.to_numeric(selected[col], errors="coerce")
        bars = ax.bar(x, values, color="#4472C4")
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars, values)
    fig.suptitle("Representative Cascade Configurations.", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = CASCADE_REPORT_DIR / "cascade_report_representative_configs_bar.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def plot_c2_appendix_heatmaps(df: pd.DataFrame) -> Path:
    c2 = df[df["cascade_id"].astype(str) == "C2"]
    if c2.empty:
        raise ValueError("C2 rows not found for appendix heatmaps.")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    metric_defs = [
        ("missed_attack_rate", "Miss Rate", "YlOrRd"),
        ("gateway_workload_ratio", "GW Load", "YlGnBu"),
        ("cloud_escalation_ratio", "Cloud Ratio", "YlGnBu"),
        ("edge_action_macro_f1_on_resolved", "Edge Macro F1", "YlGn"),
    ]
    for ax, (col, title, cmap) in zip(axes.ravel(), metric_defs):
        im = heatmap(ax, c2, col, title, cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("C2 Cascade Metrics Heatmaps.", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = CASCADE_APPENDIX_DIR / "cascade_appendix_c2_all_heatmaps.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def plot_stage_counts(df: pd.DataFrame) -> Path:
    rows = []
    for combo, terminal_threshold, gateway_threshold, label in KEY_STAGE_CONFIGS:
        row = select_config(df, combo, terminal_threshold, gateway_threshold)
        if row is None:
            continue
        copied = row.copy()
        copied["combo"] = label
        rows.append(copied)
    if not rows:
        raise ValueError("No key stage-count configs were found.")
    selected = pd.DataFrame(rows)
    count_cols = [
        "total_test_samples",
        "terminal_pass_count",
        "terminal_alert_count",
        "edge_resolved_count",
        "cloud_escalation_count",
    ]
    labels = selected["combo"].tolist()
    x = np.arange(len(labels))
    width = 0.16
    fig, ax = plt.subplots(figsize=(11, 6))
    for idx, col in enumerate(count_cols):
        positions = x + (idx - (len(count_cols) - 1) / 2) * width
        ax.bar(positions, selected[col], width, label=col.replace("_count", "").replace("_samples", ""))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Sample count")
    ax.set_title("Stage Counts of Key Cascade Configurations.")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = CASCADE_APPENDIX_DIR / "cascade_appendix_stage_counts_key_configs.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def compute_combo_mean(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("cascade_id", as_index=False)
        .agg(
            mean_miss_rate=("missed_attack_rate", "mean"),
            mean_gw_load=("gateway_workload_ratio", "mean"),
            mean_cloud_ratio=("cloud_escalation_ratio", "mean"),
            mean_edge_macro_f1=("edge_action_macro_f1_on_resolved", "mean"),
            mean_local_infer_time=("estimated_total_local_inference_time_per_1000_samples_ms", "mean"),
        )
        .sort_values("cascade_id")
    )
    return grouped.rename(columns={"cascade_id": "combo"})


def load_or_compute_combo_mean(df: pd.DataFrame) -> pd.DataFrame:
    if COMBO_MEAN_PATH.exists():
        raw = pd.read_csv(COMBO_MEAN_PATH)
        if {"cascade_id", "missed_attack_rate", "gateway_workload_ratio", "cloud_escalation_ratio"}.issubset(raw.columns):
            out = raw.rename(
                columns={
                    "cascade_id": "combo",
                    "missed_attack_rate": "mean_miss_rate",
                    "gateway_workload_ratio": "mean_gw_load",
                    "cloud_escalation_ratio": "mean_cloud_ratio",
                    "edge_action_macro_f1_on_resolved": "mean_edge_macro_f1",
                    "estimated_total_local_inference_time_per_1000_samples_ms": "mean_local_infer_time",
                }
            )
            needed = ["combo", "mean_miss_rate", "mean_gw_load", "mean_cloud_ratio", "mean_edge_macro_f1", "mean_local_infer_time"]
            if set(needed).issubset(out.columns):
                return out.loc[:, needed].sort_values("combo")
    return compute_combo_mean(df)


def plot_combo_mean_metrics(combo_mean: pd.DataFrame) -> Path:
    path_csv = CASCADE_TABLES_DIR / "cascade_appendix_combo_mean_metrics.csv"
    combo_mean.to_csv(path_csv, index=False)
    print(f"Saved combo mean CSV: {path_csv}")

    metrics = [
        ("mean_miss_rate", "mean Miss Rate"),
        ("mean_gw_load", "mean GW Load"),
        ("mean_cloud_ratio", "mean Cloud Ratio"),
        ("mean_edge_macro_f1", "mean Edge Macro F1"),
    ]
    labels = combo_mean["combo"].tolist()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True)
    axes = axes.ravel()
    for ax, (col, title) in zip(axes, metrics):
        values = pd.to_numeric(combo_mean[col], errors="coerce")
        bars = ax.bar(x, values, color="#70AD47")
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars, values)
    fig.suptitle("Average Metrics by Cascade Combo.", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = CASCADE_APPENDIX_DIR / "cascade_appendix_combo_mean_metrics.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def load_best_configs(df: pd.DataFrame) -> pd.DataFrame:
    if BEST_CONFIGS_PATH.exists():
        best = pd.read_csv(BEST_CONFIGS_PATH)
        if "skipped_reason" in best.columns:
            best = best[best["skipped_reason"].fillna("").astype(str).eq("")].copy()
        if "cascade_id" not in best.columns and {"terminal_model", "terminal_feature_set", "gateway_model", "gateway_feature_set"}.issubset(best.columns):
            best["cascade_id"] = best.apply(infer_cascade_id, axis=1)
        if not best.empty:
            sort_cols = [col for col in ["cascade_score", "missed_attack_rate"] if col in best.columns]
            if sort_cols:
                best = best.sort_values(sort_cols, ascending=[False, True][: len(sort_cols)])
            best = best.drop_duplicates(["cascade_id", "terminal_threshold", "gateway_confidence_threshold"], keep="first").head(8)
            return best

    parts = []
    parts.append(df.sort_values(["missed_attack_rate", "cloud_escalation_ratio"]).head(2))
    safe = df[df["missed_attack_rate"] <= 0.05].sort_values(["cloud_escalation_ratio", "missed_attack_rate"]).head(2)
    if not safe.empty:
        parts.append(safe)
    parts.append(df.sort_values("edge_action_macro_f1_on_resolved", ascending=False).head(2))
    if "cascade_score" in df.columns:
        parts.append(df.sort_values("cascade_score", ascending=False).head(2))
    return pd.concat(parts, ignore_index=True).drop_duplicates(
        ["cascade_id", "terminal_threshold", "gateway_confidence_threshold"],
        keep="first",
    ).head(8)


def plot_best_configs_bar(best: pd.DataFrame) -> Path:
    best = best.copy()
    best["label"] = best.apply(
        lambda row: f"{row['cascade_id']}-{float(row['terminal_threshold']):.2f}/{float(row['gateway_confidence_threshold']):.2f}",
        axis=1,
    )
    metrics = [
        ("missed_attack_rate", "Miss Rate"),
        ("gateway_workload_ratio", "GW Load"),
        ("cloud_escalation_ratio", "Cloud Ratio"),
        ("edge_action_macro_f1_on_resolved", "Edge Macro F1"),
    ]
    labels = best["label"].tolist()
    x = np.arange(len(labels))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, (col, title) in enumerate(metrics):
        positions = x + (idx - (len(metrics) - 1) / 2) * width
        ax.bar(positions, best[col], width, label=title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Ratio / F1")
    ax.set_title("Best Cascade Configurations.")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = CASCADE_APPENDIX_DIR / "cascade_appendix_best_configs_bar.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    ensure_runtime_dirs()
    metrics = load_metrics()

    generated: list[Path] = []
    generated.append(
        combo_scatter(
            metrics,
            "cloud_escalation_ratio",
            "missed_attack_rate",
            CASCADE_REPORT_DIR / "cascade_report_miss_cloud_tradeoff.png",
            "Cascade Trade-off: Miss Rate vs Cloud Ratio.",
            "Cloud Ratio",
            "Miss Rate",
            annotate=True,
        )
    )
    generated.append(plot_c2_report_heatmaps(metrics))
    representative = select_representative_configs(metrics)
    generated.append(CASCADE_TABLES_DIR / "cascade_report_representative_configs.csv")
    generated.append(plot_representative_configs_bar(representative))

    generated.append(
        combo_scatter(
            metrics,
            "gateway_workload_ratio",
            "missed_attack_rate",
            CASCADE_APPENDIX_DIR / "cascade_appendix_gwload_miss_tradeoff.png",
            "GW Load vs Miss Rate.",
            "GW Load",
            "Miss Rate",
        )
    )
    generated.append(
        combo_scatter(
            metrics,
            "cloud_escalation_ratio",
            "edge_action_macro_f1_on_resolved",
            CASCADE_APPENDIX_DIR / "cascade_appendix_edgef1_cloud_tradeoff.png",
            "Edge Macro F1 vs Cloud Ratio.",
            "Cloud Ratio",
            "Edge Macro F1",
        )
    )
    generated.append(plot_c2_appendix_heatmaps(metrics))
    generated.append(plot_stage_counts(metrics))
    combo_mean = load_or_compute_combo_mean(metrics)
    generated.append(plot_combo_mean_metrics(combo_mean))
    generated.append(CASCADE_TABLES_DIR / "cascade_appendix_combo_mean_metrics.csv")
    best_configs = load_best_configs(metrics)
    generated.append(plot_best_configs_bar(best_configs))

    print("Generated cascade report/appendix files:")
    for path in generated:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
