from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.config import (
    DATA_TAG,
    DEFAULT_CHUNK_SIZE,
    MISSING_VALUE_DROP_THRESHOLD,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_CLASSES,
    RAW_DIR,
    TEST_SIZE,
    ensure_runtime_dirs,
)
from src.data.label_mapping import normalize_labels_dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the multiclass10000 split used by the layered IoT IDS paper."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--data-tag", default=DATA_TAG)
    parser.add_argument("--max-per-class", type=int, default=10_000)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--drop-other", action="store_true", default=True)
    return parser.parse_args()


def list_raw_csv_files(raw_dir: Path) -> list[Path]:
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. Put CICIoT2023 merged_csv files there first."
        )
    return csv_files


def read_sampled_raw_csv_files(args: argparse.Namespace) -> pd.DataFrame:
    csv_files = list_raw_csv_files(args.raw_dir)
    max_per_class = args.max_per_class
    rng = np.random.default_rng(args.random_state)
    reservoirs: dict[str, pd.DataFrame] = {}
    scanned_rows = 0

    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be a positive integer.")
    if max_per_class is None or max_per_class <= 0:
        raise ValueError("--max-per-class must be a positive integer for multiclass10000 preparation.")

    print(
        "Using chunked class-balanced sampling for multiclass10000 preparation. "
        f"chunk_size={args.chunk_size}, max_per_class={max_per_class}."
    )

    for csv_file in csv_files:
        print(f"Reading raw CSV in chunks: {csv_file}")
        for chunk_index, chunk in enumerate(
            pd.read_csv(csv_file, low_memory=False, chunksize=args.chunk_size), start=1
        ):
            scanned_rows += len(chunk)
            chunk.columns = [str(column).strip() for column in chunk.columns]
            chunk = chunk.loc[:, ~chunk.columns.duplicated()]
            chunk = normalize_labels_dataframe(chunk)
            if args.drop_other:
                chunk = chunk[chunk["category_label"] != "Other"].copy()
            if chunk.empty:
                continue

            chunk["_sample_key"] = rng.random(len(chunk))
            for class_label, group in chunk.groupby("category_label"):
                existing = reservoirs.get(class_label)
                combined = group if existing is None else pd.concat([existing, group], ignore_index=True)
                if len(combined) > max_per_class:
                    combined = combined.nsmallest(max_per_class, "_sample_key")
                reservoirs[class_label] = combined.reset_index(drop=True)

            if chunk_index % 10 == 0:
                counts = {label: len(frame) for label, frame in reservoirs.items()}
                print(f"  scanned_rows={scanned_rows}, current sampled counts={counts}")

    if not reservoirs:
        raise ValueError("No usable rows were sampled from the raw CSV files.")

    sampled = pd.concat(reservoirs.values(), ignore_index=True)
    sampled = sampled.drop(columns=["_sample_key"], errors="ignore")
    sampled = sampled.sample(frac=1.0, random_state=args.random_state).reset_index(drop=True)
    counts = sampled["category_label"].value_counts().to_dict()
    print(
        f"Finished chunked sampling from {len(csv_files)} file(s), "
        f"scanned_rows={scanned_rows}, sampled_rows={len(sampled)}, sampled_counts={counts}."
    )
    return sampled


def clean_feature_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    print("Cleaning feature columns.")
    protected_columns = {"label", "binary_label", "category_label"}
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how="all")

    feature_columns = [column for column in df.columns if column not in protected_columns]
    for column in feature_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.drop_duplicates()

    feature_columns = [column for column in df.columns if column not in protected_columns]
    empty_columns = [column for column in feature_columns if df[column].isna().all()]
    if empty_columns:
        print(f"Dropping {len(empty_columns)} all-empty/non-numeric feature column(s).")
        df = df.drop(columns=empty_columns)

    feature_columns = [column for column in df.columns if column not in protected_columns]
    missing_ratio = df[feature_columns].isna().mean()
    high_missing_columns = missing_ratio[missing_ratio > MISSING_VALUE_DROP_THRESHOLD].index.tolist()
    if high_missing_columns:
        print(
            f"Dropping {len(high_missing_columns)} feature column(s) with missing ratio "
            f"> {MISSING_VALUE_DROP_THRESHOLD:.0%}."
        )
        df = df.drop(columns=high_missing_columns)

    feature_columns = [column for column in df.columns if column not in protected_columns]
    numeric_columns = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(df[column])
    ]
    dropped_non_numeric = sorted(set(feature_columns) - set(numeric_columns))
    if dropped_non_numeric:
        print(f"Dropping {len(dropped_non_numeric)} non-numeric feature column(s).")

    keep_columns = numeric_columns + [column for column in protected_columns if column in df.columns]
    cleaned = df[keep_columns].copy()
    print(f"Remaining numeric feature count: {len(numeric_columns)}.")
    return cleaned, numeric_columns


def validate_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["category_label"].value_counts()
    too_small = counts[counts < 2]
    if not too_small.empty:
        print(
            "Dropping class(es) with fewer than 2 samples because stratified train/test "
            f"split is impossible: {too_small.to_dict()}"
        )
        df = df[~df["category_label"].isin(too_small.index)].copy()
    if df["category_label"].nunique() < 2:
        raise ValueError(
            f"Need at least two classes after filtering. Current distribution: "
            f"{df['category_label'].value_counts().to_dict()}"
        )
    return df


def validate_stratified_split(y: pd.Series, test_size: float) -> None:
    n_classes = y.nunique()
    n_samples = len(y)
    n_test = math.ceil(n_samples * test_size)
    n_train = n_samples - n_test
    if n_test < n_classes or n_train < n_classes:
        raise ValueError(
            "Stratified split would be invalid because train or test set has fewer rows "
            "than the number of classes. Increase --max-per-class or adjust --test-size. "
            f"rows={n_samples}, classes={n_classes}, test_rows={n_test}, train_rows={n_train}"
        )


def prepare_dataset(args: argparse.Namespace) -> Path:
    ensure_runtime_dirs()
    out_dir = args.out_dir / args.data_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    df = read_sampled_raw_csv_files(args)
    df = validate_class_distribution(df)
    df, feature_columns = clean_feature_columns(df)
    df = df[df["category_label"].isin(RAW_CLASSES)].copy()
    df = validate_class_distribution(df)

    X = df[feature_columns].copy()
    y = df["category_label"].astype(str).copy()
    validate_stratified_split(y, args.test_size)

    print(
        f"Splitting data: test_size={args.test_size}, "
        f"rows={len(df)}, features={len(feature_columns)}."
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(medians).fillna(0)
    X_test = X_test.fillna(medians).fillna(0)

    X_train.to_csv(out_dir / "multiclass_X_train.csv", index=False)
    X_test.to_csv(out_dir / "multiclass_X_test.csv", index=False)
    y_train.to_frame(name="category_label").to_csv(out_dir / "multiclass_y_train.csv", index=False)
    y_test.to_frame(name="category_label").to_csv(out_dir / "multiclass_y_test.csv", index=False)

    distribution = pd.DataFrame(
        {
            "label": RAW_CLASSES,
            "total": [int((y == label).sum()) for label in RAW_CLASSES],
            "train": [int((y_train == label).sum()) for label in RAW_CLASSES],
            "test": [int((y_test == label).sum()) for label in RAW_CLASSES],
        }
    )
    distribution.to_csv(out_dir / "class_distribution.csv", index=False)
    (out_dir / "feature_columns.txt").write_text("\n".join(feature_columns), encoding="utf-8")

    print(f"Saved processed dataset to: {out_dir}")
    return out_dir


def main() -> None:
    args = parse_args()
    prepare_dataset(args)


if __name__ == "__main__":
    main()
