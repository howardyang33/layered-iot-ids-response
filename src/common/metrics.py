from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.common.config import BINARY_CLASSES, RESPONSE_ACTIONS


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def terminal_binary_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    task: str,
    model_name: str,
    feature_set: str,
    feature_count: int,
    attack_threshold: float,
    train_time_sec: float,
    inference_time_sec: float,
    model_size_kb: float,
) -> dict:
    y_true = pd.Series(y_true).astype(str)
    y_pred = pd.Series(y_pred).astype(str)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=["Attack"],
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=BINARY_CLASSES)
    tn, fp, fn, tp = cm.ravel()
    total = len(y_true)

    return {
        "task": task,
        "model": model_name,
        "feature_set": feature_set,
        "feature_count": feature_count,
        "attack_threshold": attack_threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_attack": precision[0],
        "recall_attack": recall[0],
        "f1_attack": f1[0],
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "missed_attack_rate": _safe_div(fn, fn + tp),
        "gateway_workload_ratio": _safe_div(int((y_pred == "Attack").sum()), total),
        "train_time_sec": train_time_sec,
        "inference_time_sec": inference_time_sec,
        "inference_time_per_sample_ms": _safe_div(inference_time_sec * 1000.0, total),
        "inference_time_per_1000_samples_ms": _safe_div(inference_time_sec * 1000.0, total) * 1000.0,
        "model_size_kb": model_size_kb,
    }


def gateway_action_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    model_name: str,
    feature_set: str,
    feature_count: int,
    train_time_sec: float,
    inference_time_sec: float,
    model_size_kb: float,
) -> dict:
    y_true = pd.Series(y_true).astype(str)
    y_pred = pd.Series(y_pred).astype(str)
    macro = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
        labels=RESPONSE_ACTIONS,
    )
    weighted = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
        labels=RESPONSE_ACTIONS,
    )
    total = len(y_true)
    confidence = np.asarray(confidence, dtype=float)

    row = {
        "task": "gateway_action",
        "model": model_name,
        "feature_set": feature_set,
        "feature_count": feature_count,
        "action_accuracy": accuracy_score(y_true, y_pred),
        "action_macro_precision": macro[0],
        "action_macro_recall": macro[1],
        "action_macro_f1": macro[2],
        "action_weighted_precision": weighted[0],
        "action_weighted_recall": weighted[1],
        "action_weighted_f1": weighted[2],
        "train_time_sec": train_time_sec,
        "inference_time_sec": inference_time_sec,
        "inference_time_per_sample_ms": _safe_div(inference_time_sec * 1000.0, total),
        "inference_time_per_1000_samples_ms": _safe_div(inference_time_sec * 1000.0, total) * 1000.0,
        "model_size_kb": model_size_kb,
    }
    for threshold in [0.50, 0.60, 0.70, 0.80]:
        row[f"low_confidence_ratio_at_{threshold:.2f}".replace(".", "_")] = float(
            np.mean(confidence < threshold)
        )
    return row


def action_classification_report_df(y_true, y_pred) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        labels=RESPONSE_ACTIONS,
        zero_division=0,
        output_dict=True,
    )
    return pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "class"})
