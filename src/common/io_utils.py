from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml


def require_file(path: Path | str, hint: str | None = None) -> None:
    path = Path(path)
    if path.exists():
        return
    message = f"Required file not found: {path}"
    if hint:
        message += f"\nHint: {hint}"
    raise FileNotFoundError(message)


def load_yaml(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    require_file(path)
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def save_joblib_model(model: Any, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model_size_kb(path)


def load_joblib_model(path: Path) -> Any:
    require_file(path)
    return joblib.load(path)


def model_size_kb(path: Path) -> float:
    require_file(path)
    return path.stat().st_size / 1024.0


def print_unique_values(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column not in df.columns:
            continue
        print(f"Available {column}:")
        for value in sorted(df[column].astype(str).unique()):
            print(f"  - {value}")
