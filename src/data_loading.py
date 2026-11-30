"""Load, validate and audit the E-Commerce Shipping dataset for dl-labs.

Dataset: "E-Commerce Shipping Data" (Kaggle: prachi13/customer-analytics),
expected at ``data/ecommerce_shipping/Train.csv``. It is not downloaded
automatically; see the README for acquisition instructions.

Target semantics (``Reached.on.Time_Y.N``), despite the column name:

* ``1`` = Late Delivery: the shipment did NOT reach on time (positive class)
* ``0`` = On Time: the shipment reached on time

This module only reads and checks the original data. It never modifies the
file, fills missing values, removes rows, encodes, scales, splits, converts
to tensors or touches PyTorch/GPU; those steps belong to the LAB notebooks.
"""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src import config_loader
from src.config_loader import ECOMMERCE_SHIPPING_SCHEMA, load_config, resolve_project_path, validate_config

DATASET_NAME = "ecommerce_shipping"
CSV_ENCODING = "utf-8-sig"  # the original file starts with a UTF-8 byte order mark
TARGET_VALUES = (0, 1)
_HASH_CHUNK_BYTES = 1024 * 1024


class DatasetValidationError(ValueError):
    """Raised when a dataset file or its contents violate the dataset contract."""


# ---------------------------------------------------------------------------
# File location and identity
# ---------------------------------------------------------------------------


def get_dataset_path(config: dict[str, Any], dataset_name: str) -> Path:
    """Resolve a dataset registered under ``config["data"]`` to an absolute path.

    The configured dataset directory and dataset file are resolved separately
    (following symlinks), and the file must stay inside the directory. This
    blocks paths, or symlinks, that point elsewhere inside the project.
    The file does not need to exist yet.
    """
    registry = config["data"]
    if dataset_name not in registry:
        raise DatasetValidationError(
            f"Unknown dataset {dataset_name!r}. Registered datasets: {', '.join(sorted(registry))}."
        )
    dataset_dir = resolve_project_path(config["dataset_dir"])
    dataset_path = resolve_project_path(registry[dataset_name])
    if dataset_path == dataset_dir or not dataset_path.is_relative_to(dataset_dir):
        raise DatasetValidationError(
            f"Dataset {dataset_name!r} resolves to {dataset_path}, which is outside the "
            f"dataset directory {dataset_dir}."
        )
    return dataset_path


def require_file(path: Path) -> Path:
    """Return ``path`` if it is an existing file, otherwise raise an actionable error."""
    if path.is_file():
        return path
    if path.exists():
        raise DatasetValidationError(f"Expected a dataset file but found a directory or special file: {path}")
    try:
        placement = path.relative_to(config_loader.get_project_root()).as_posix()
    except ValueError:
        placement = str(path)
    raise FileNotFoundError(
        f"Required dataset file not found:\n{path}\n\n"
        f"Place the original dataset file at:\n{placement}\n\n"
        "The dataset is not downloaded automatically.\n"
        "See the repository README (Dataset Setup & Validation) for acquisition instructions."
    )


def compute_dataset_fingerprint(path: Path) -> str:
    """Return the SHA-256 hex digest of the raw file bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _check_csv_structure(path: Path) -> None:
    """Check the raw CSV layout before pandas parses it.

    pandas renames duplicate headers (``a``, ``a.1``), silently skips blank lines
    and pads short rows with missing values, so these are checked here first.
    """
    with open(path, encoding=CSV_ENCODING, newline="") as file:
        reader = csv.reader(file, strict=True)
        try:
            header = next(reader, None)
            if header is None:
                raise DatasetValidationError(f"Dataset file is empty: {path}")
            duplicates = sorted({name for name in header if header.count(name) > 1})
            if duplicates:
                raise DatasetValidationError(f"Duplicate column names in CSV header: {', '.join(duplicates)}")
            record_count = 0
            for row in reader:
                if len(row) != len(header):
                    raise DatasetValidationError(
                        f"Malformed CSV at line {reader.line_num}: expected {len(header)} fields, "
                        f"found {len(row)}."
                    )
                record_count += 1
        except csv.Error as error:
            raise DatasetValidationError(f"Malformed CSV at line {reader.line_num}: {error}") from error
        except UnicodeDecodeError as error:
            raise DatasetValidationError(f"Dataset is not valid UTF-8 text: {path}: {error}") from error
    if record_count == 0:
        raise DatasetValidationError(f"Dataset contains a header but no records: {path}")


def _parse_columns(raw: pd.DataFrame, schema: dict[str, str]) -> pd.DataFrame:
    """Convert raw string columns to their schema types, failing on any invalid value.

    Categorical columns stay as the original strings. Numeric columns accept any
    valid number notation (``12``, ``12.5``, ``1.2e3``); integer-typed columns
    must hold whole numbers. Nothing is filled, clipped or dropped.
    """
    parsed = raw.copy()
    for column, kind in schema.items():
        if column not in raw.columns or kind == "categorical":
            continue
        text = raw[column]
        numbers = pd.to_numeric(text, errors="coerce")
        invalid = numbers.isna() & (text.str.strip() != "")
        if invalid.any():
            row = invalid.idxmax()
            raise DatasetValidationError(
                f"Column {column!r} contains a non-numeric value {text[row]!r} at CSV line {row + 2}."
            )
        finite = numbers.notna() & numbers.abs().lt(math.inf)
        if kind != "numeric" and finite.all():
            fractional = numbers != numbers.round()
            if fractional.any():
                row = fractional.idxmax()
                raise DatasetValidationError(
                    f"Column {column!r} must contain whole numbers; found {text[row]!r} at CSV line {row + 2}."
                )
            if numbers.abs().max() >= 2**63:
                raise DatasetValidationError(f"Column {column!r} contains integers outside the int64 range.")
            numbers = numbers.astype("int64")
        # Missing and non-finite values are left in place and reported by validation.
        parsed[column] = numbers
    return parsed


def load_ecommerce_shipping(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load the original E-Commerce Shipping dataset and enforce its contract.

    Args:
        config: Loaded configuration. Defaults to ``load_config()``.

    Returns:
        The validated dataset with original column names and values.
        Categorical columns are strings; numeric columns are int64 or float64.

    Raises:
        FileNotFoundError: If the dataset file is missing.
        DatasetValidationError: If the file or its contents violate the contract.
    """
    config = load_config() if config is None else config
    path = require_file(get_dataset_path(config, DATASET_NAME))
    _check_csv_structure(path)
    try:
        raw = pd.read_csv(
            path,
            encoding=CSV_ENCODING,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            skip_blank_lines=False,
            on_bad_lines="error",
        )
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DatasetValidationError(f"Could not parse dataset CSV {path}: {error}") from error
    dataframe = _parse_columns(raw, ECOMMERCE_SHIPPING_SCHEMA)
    validate_ecommerce_shipping(dataframe, config)
    return dataframe


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------


def _is_valid_category(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def validate_ecommerce_shipping(dataframe: pd.DataFrame, config: dict[str, Any]) -> None:
    """Enforce the dataset contract on a loaded DataFrame without modifying it.

    Column order does not matter; columns are matched by name.

    Raises:
        DatasetValidationError: Describing the first contract violation found.
    """
    schema = ECOMMERCE_SHIPPING_SCHEMA
    target = config["lab01"]["target"]
    columns = [str(c) for c in dataframe.columns]

    duplicates = sorted({c for c in columns if columns.count(c) > 1})
    if duplicates:
        raise DatasetValidationError(f"Duplicate column names: {', '.join(duplicates)}")
    missing = [c for c in schema if c not in columns]
    if missing:
        raise DatasetValidationError(f"Missing required column(s): {', '.join(missing)}")
    unexpected = [c for c in columns if c not in schema]
    if unexpected:
        raise DatasetValidationError(f"Unexpected column(s): {', '.join(unexpected)}")
    if dataframe.empty:
        raise DatasetValidationError("Dataset contains no records.")

    missing_counts = {c: int(dataframe[c].isna().sum()) for c in schema}
    with_missing = {c: n for c, n in missing_counts.items() if n}
    if with_missing:
        raise DatasetValidationError(
            "Missing values are not allowed (no imputation is applied): "
            + ", ".join(f"{c}={n}" for c, n in with_missing.items())
        )

    for column, kind in schema.items():
        series = dataframe[column]
        if kind == "categorical":
            valid = series.map(_is_valid_category)
            if not valid.all():
                raise DatasetValidationError(
                    f"Column {column!r} must contain non-empty strings; "
                    f"found {series[~valid].iloc[0]!r} ({int((~valid).sum())} invalid value(s))."
                )
            continue
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise DatasetValidationError(f"Column {column!r} must be numeric, got dtype {series.dtype}.")
        non_finite = int((~series.map(math.isfinite)).sum())
        if non_finite:
            raise DatasetValidationError(f"Column {column!r} contains {non_finite} non-finite value(s).")
        if kind != "numeric" and not pd.api.types.is_integer_dtype(series):
            raise DatasetValidationError(f"Column {column!r} must have an integer dtype, got {series.dtype}.")

    target_values = set(dataframe[target].unique().tolist())
    if not target_values <= set(TARGET_VALUES):
        unexpected_values = sorted(target_values - set(TARGET_VALUES))
        raise DatasetValidationError(
            f"Target {target!r} must contain only 0 (On Time) and 1 (Late Delivery); found {unexpected_values}."
        )
    if target_values != set(TARGET_VALUES):
        raise DatasetValidationError(
            f"Target {target!r} must contain both classes 0 and 1; found only {sorted(target_values)}."
        )

    # Exact duplicates are checked first: they also repeat the ID, but are a distinct finding.
    duplicate_rows = int(dataframe.duplicated().sum())
    if duplicate_rows:
        raise DatasetValidationError(f"Dataset contains {duplicate_rows} exact duplicate row(s).")
    duplicate_ids = int(dataframe["ID"].duplicated().sum())
    if duplicate_ids:
        raise DatasetValidationError(f"Column 'ID' must be unique; found {duplicate_ids} duplicate ID(s).")


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def _json_number(value: Any) -> int | float | None:
    """Convert a NumPy/pandas scalar to a JSON-safe Python number (NaN/inf -> None)."""
    if value is None or pd.isna(value):
        return None
    if pd.api.types.is_integer(value):
        return int(value)
    number = float(value)
    return number if math.isfinite(number) else None


def audit_ecommerce_shipping(dataframe: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Describe the dataset's quality without modifying or judging it.

    Returns a JSON-serializable dictionary. Non-finite statistics are reported
    as ``None``. The audit is descriptive (dataset qualification only); it must
    not be used to tune features, thresholds or models.
    """
    lab = config["lab01"]
    target = lab["target"]
    categorical = list(lab["features"]["categorical"])
    numerical = list(lab["features"]["numerical"])
    features = categorical + numerical
    required = [target, *features, *(["ID"] if "ID" in dataframe.columns else [])]
    absent = [c for c in required if c not in dataframe.columns]
    if absent:
        raise DatasetValidationError(f"Cannot audit: missing column(s): {', '.join(absent)}")

    row_count = len(dataframe)
    missing = {
        str(c): {
            "count": int(dataframe[c].isna().sum()),
            "percentage": float(dataframe[c].isna().mean() * 100) if row_count else 0.0,
        }
        for c in dataframe.columns
    }

    # Rows whose selected feature values also occur in another row. Distinct IDs
    # with identical features are not treated as duplicate shipments.
    shared = dataframe.duplicated(subset=features, keep=False)
    # Shared feature combinations whose rows carry different target values.
    conflicting = dataframe.groupby(features, dropna=False)[target].transform("nunique") > 1
    duplicates = {
        "exact_duplicate_rows": int(dataframe.duplicated().sum()),
        "duplicate_ids": int(dataframe["ID"].duplicated().sum()) if "ID" in dataframe.columns else None,
        "rows_sharing_selected_features": int(shared.sum()),
        "shared_selected_feature_combinations": int(dataframe.loc[shared, features].drop_duplicates().shape[0]),
        "rows_in_conflicting_target_combinations": int(conflicting.sum()),
        "conflicting_target_combinations": int(dataframe.loc[conflicting, features].drop_duplicates().shape[0]),
    }

    numerical_summary = {}
    for column in numerical:
        series = pd.to_numeric(dataframe[column], errors="coerce")
        finite = series[series.map(lambda v: pd.notna(v) and math.isfinite(v))]
        numerical_summary[column] = {
            "count": int(finite.count()),
            "min": _json_number(finite.min()),
            "max": _json_number(finite.max()),
            "mean": _json_number(finite.mean()),
            "std": _json_number(finite.std()),
            "median": _json_number(finite.median()),
            "q1": _json_number(finite.quantile(0.25)),
            "q3": _json_number(finite.quantile(0.75)),
            "non_finite_count": int(series.notna().sum() - finite.count()),
        }

    categorical_summary = {}
    for column in categorical:
        series = dataframe[column]
        frequencies = series.value_counts(dropna=True)
        categorical_summary[column] = {
            "unique_count": int(frequencies.size),
            "categories": sorted(str(v) for v in frequencies.index),
            "frequencies": {str(k): int(v) for k, v in sorted(frequencies.items(), key=lambda kv: str(kv[0]))},
            "missing_count": int(series.isna().sum()),
            "empty_count": int(series.map(lambda v: isinstance(v, str) and v.strip() == "").sum()),
        }

    counts = dataframe[target].value_counts(dropna=False)
    class_counts = {str(int(v)) if pd.notna(v) else "missing": int(n) for v, n in sorted(counts.items(), key=lambda kv: str(kv[0]))}
    known = {c: class_counts.get(str(c), 0) for c in TARGET_VALUES}
    target_distribution = {
        "column": target,
        "positive_class": lab["positive_class"],
        "labels": {"0": "On Time", "1": "Late Delivery (did NOT reach on time)"},
        "counts": class_counts,
        "percentages": {k: (n / row_count * 100 if row_count else 0.0) for k, n in class_counts.items()},
        "majority_class": max(known, key=known.get) if row_count else None,
        "minority_class": min(known, key=known.get) if row_count else None,
    }

    return {
        "row_count": row_count,
        "column_count": int(dataframe.shape[1]),
        "columns": [str(c) for c in dataframe.columns],
        "dtypes": {str(c): str(t) for c, t in dataframe.dtypes.items()},
        "missing_values": {
            "total": int(dataframe.isna().sum().sum()),
            "per_column": missing,
        },
        "duplicates": duplicates,
        "numerical_summary": numerical_summary,
        "categorical_summary": categorical_summary,
        "target_distribution": target_distribution,
    }


# ---------------------------------------------------------------------------
# Feature and target extraction
# ---------------------------------------------------------------------------


def select_lab01_features(dataframe: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Return the raw LAB01 feature matrix ``X`` and target vector ``y``.

    ``X`` holds the configured categorical features followed by the numerical
    features, in the order given in settings.yaml, with unchanged raw values
    (no encoding or scaling). ``y`` is the target column. Both keep the input
    index. The input DataFrame is not modified.

    ``X`` has 7 raw columns; the network input size is only known after
    preprocessing (one-hot encoding), so it must not be hard-coded as 7.

    The configuration is validated again here, so a dictionary changed after
    loading cannot bypass the approved LAB01 feature contract.

    Raises:
        ConfigurationError: If the configuration violates the contract.
        DatasetValidationError: If the DataFrame lacks a required column.
    """
    validate_config(config)
    lab = config["lab01"]
    target = lab["target"]
    feature_columns = [*lab["features"]["categorical"], *lab["features"]["numerical"]]
    absent = [c for c in [*feature_columns, target] if c not in dataframe.columns]
    if absent:
        raise DatasetValidationError(f"Missing column(s) for LAB01 features: {', '.join(absent)}")
    X = dataframe.loc[:, feature_columns].copy()
    y = dataframe[target].copy()
    return X, y
