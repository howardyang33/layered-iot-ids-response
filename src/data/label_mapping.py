from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.common.config import RAW_CLASSES, RESPONSE_ACTIONS


LABEL_CANDIDATES = (
    "Label",
    "label",
    "Attack_type",
    "attack_type",
    "Class",
    "class",
)

RESPONSE_ACTION_MAP = {
    "Benign": "Allow",
    "DDoS": "Flood_Control",
    "DoS": "Flood_Control",
    "Mirai": "Flood_Control",
    "Recon": "Recon_Block",
    "Web-based": "App_Auth_Protection",
    "Brute Force": "App_Auth_Protection",
    "Spoofing": "Spoofing_Isolation",
}


def find_label_column(columns: Iterable[str]) -> str:
    stripped_columns = {str(column).strip(): str(column).strip() for column in columns}
    for candidate in LABEL_CANDIDATES:
        if candidate in stripped_columns:
            return stripped_columns[candidate]
    raise ValueError(
        "Could not find a label column. Expected one of: " + ", ".join(LABEL_CANDIDATES)
    )


def map_binary_from_raw_label(value: str) -> str:
    text = str(value).strip().lower()
    return "Benign" if "benign" in text else "Attack"


def map_coarse_category_from_raw_label(value: str) -> str:
    text = str(value).strip().lower()
    if "benign" in text:
        return "Benign"
    if "ddos" in text:
        return "DDoS"
    if "dos" in text:
        return "DoS"
    if "recon" in text or "scan" in text:
        return "Recon"
    if (
        "web" in text
        or "browserhijacking" in text
        or "commandinjection" in text
        or "sqlinjection" in text
        or "xss" in text
        or "uploading_attack" in text
    ):
        return "Web-based"
    if "brute" in text:
        return "Brute Force"
    if "spoof" in text:
        return "Spoofing"
    if "mirai" in text:
        return "Mirai"
    return "Other"


def normalize_labels_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    label_column = find_label_column(df.columns)
    if label_column != "label":
        df = df.rename(columns={label_column: "label"})

    for generated_column in ("binary_label", "category_label"):
        if generated_column in df.columns:
            df = df.drop(columns=[generated_column])

    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"] != ""].copy()
    df["binary_label"] = df["label"].apply(map_binary_from_raw_label)
    df["category_label"] = df["label"].apply(map_coarse_category_from_raw_label)
    return df


def map_to_binary_labels(y: Iterable[str]) -> pd.Series:
    values = pd.Series(y).astype(str)
    return pd.Series(np.where(values == "Benign", "Benign", "Attack"), index=values.index)


def map_to_response_actions(y: Iterable[str]) -> pd.Series:
    values = pd.Series(y).astype(str)
    unknown = sorted(set(values.unique()) - set(RAW_CLASSES))
    if unknown:
        raise ValueError(f"Found labels outside the supported coarse classes: {unknown}")
    mapped = values.map(RESPONSE_ACTION_MAP)
    if mapped.isna().any():
        unknown = sorted(values[mapped.isna()].unique().tolist())
        raise ValueError(f"Found labels that cannot be mapped to response actions: {unknown}")
    if sorted(mapped.unique()) == []:
        raise ValueError("Response action mapping produced no labels.")
    unexpected = sorted(set(mapped.unique()) - set(RESPONSE_ACTIONS))
    if unexpected:
        raise ValueError(f"Unexpected response action labels: {unexpected}")
    return pd.Series(mapped, index=values.index)
