from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def save_confusion_matrix(
    y_true,
    y_pred,
    labels: list[str],
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.3), max(6, len(labels) * 1.1)))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_feature_importance(importances: pd.DataFrame, top_n: int, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    top = importances.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.28)))
    ax.barh(top["feature"], top["importance"], color="#4472C4")
    ax.set_xlabel("Random Forest feature importance")
    ax.set_ylabel("Feature")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_metric_vs_threshold(df: pd.DataFrame, metric: str, path: Path, title: str, ylabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    grouped = df.groupby(["model", "feature_set"], sort=False)
    for (model, feature_set), group in grouped:
        group = group.sort_values("attack_threshold")
        ax.plot(
            group["attack_threshold"],
            group[metric],
            marker="o",
            linewidth=1.2,
            label=f"{model}-{feature_set}",
        )
    ax.set_xlabel("Attack decision threshold")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_grouped_metric(
    df: pd.DataFrame,
    metric: str,
    path: Path,
    title: str,
    ylabel: str,
    log_y: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pivot = df.pivot_table(index="feature_set", columns="model", values=metric, aggfunc="mean")
    order = [item for item in ["top5", "top10", "top20", "all"] if item in pivot.index]
    pivot = pivot.loc[order] if order else pivot

    fig, ax = plt.subplots(figsize=(10, 6))
    pivot.plot(kind="bar", ax=ax)
    ax.set_xlabel("Feature set")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    size: str,
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    label_columns: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    sizes = pd.to_numeric(df[size], errors="coerce").fillna(1.0)
    sizes = 40 + 260 * (sizes / sizes.max()) if sizes.max() > 0 else 80
    ax.scatter(df[x], df[y], s=sizes, alpha=0.65, color="#4472C4", edgecolor="black", linewidth=0.5)
    if label_columns:
        for _, row in df.iterrows():
            label = "-".join(str(row[col]) for col in label_columns if col in row)
            ax.annotate(label, (row[x], row[y]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_heatmap(
    matrix: pd.DataFrame,
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    colorbar_label: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.iloc[i, j]:.3f}", ha="center", va="center", fontsize=9)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_bar_counts(labels: list[str], values: list[float], path: Path, title: str, ylabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color="#70AD47")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {path}")
