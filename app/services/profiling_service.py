"""Automated data quality profiling service.

Detects missing values, duplicate rows, incorrect data types, inconsistent
column names, empty columns, and potential numeric outliers (IQR method).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.services.file_service import load_dataset_dataframe
from app.utils.config import Settings

_DATE_HINT_PATTERN = re.compile(r"[-/:]|[A-Za-z]{3,}")
_CURRENCY_COMMA_PATTERN = re.compile(r"[$€£₹,\s]")
_SNAKE_CASE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_TYPE_INFERENCE_THRESHOLD = 0.80


def normalize_column_name(name: Any) -> str:
    """Convert an arbitrary column header into a clean snake_case identifier."""
    text = str(name).strip()
    # Insert underscores between camelCase / PascalCase transitions before lowering
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "column"
    if text[0].isdigit():
        text = f"col_{text}"
    return text


def build_column_rename_map(columns: pd.Index | list[Any]) -> dict[str, str]:
    """Build a collision-free mapping of original column names to snake_case names."""
    rename_map: dict[str, str] = {}
    seen: dict[str, int] = {}

    for raw_col in columns:
        raw_str = str(raw_col)
        base = normalize_column_name(raw_str)
        count = seen.get(base, 0) + 1
        seen[base] = count
        candidate = base if count == 1 else f"{base}_{count}"
        while candidate in rename_map.values():
            count += 1
            seen[base] = count
            candidate = f"{base}_{count}"
        rename_map[raw_str] = candidate

    return rename_map


def _non_empty_text_series(series: pd.Series) -> pd.Series:
    """Return stripped non-empty string values from a series."""
    as_str = series.dropna().astype("string").str.strip()
    return as_str[as_str != ""]


def infer_numeric_series(series: pd.Series) -> pd.Series | None:
    """Attempt to convert a text-like series to numeric if >=80% of values parse cleanly."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return None
    if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
        return None

    non_empty = _non_empty_text_series(series)
    if len(non_empty) == 0:
        return None

    cleaned_non_empty = non_empty.str.replace(_CURRENCY_COMMA_PATTERN, "", regex=True)
    parsed_sample = pd.to_numeric(cleaned_non_empty, errors="coerce")
    success_ratio = float(parsed_sample.notna().mean())
    if success_ratio < _TYPE_INFERENCE_THRESHOLD:
        return None

    full_cleaned = (
        series.astype("string")
        .str.strip()
        .replace("", pd.NA)
        .str.replace(_CURRENCY_COMMA_PATTERN, "", regex=True)
    )
    return pd.to_numeric(full_cleaned, errors="coerce")


def infer_datetime_series(series: pd.Series) -> pd.Series | None:
    """Attempt to convert a text-like series to datetime if >=80% parse as dates."""
    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return None
    if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
        return None

    non_empty = _non_empty_text_series(series)
    if len(non_empty) == 0:
        return None

    # Require date-like characters so plain numeric strings are not treated as epoch dates
    has_date_hints = float(non_empty.str.contains(_DATE_HINT_PATTERN, regex=True).mean())
    if has_date_hints < _TYPE_INFERENCE_THRESHOLD:
        return None

    parsed_sample = pd.to_datetime(non_empty, errors="coerce", format="mixed")
    if float(parsed_sample.notna().mean()) < _TYPE_INFERENCE_THRESHOLD:
        return None

    full_cleaned = series.astype("string").str.strip().replace("", pd.NA)
    return pd.to_datetime(full_cleaned, errors="coerce", format="mixed")


def is_effectively_empty(series: pd.Series) -> bool:
    """Return True if all entries in a series are null or blank strings."""
    if series.isna().all():
        return True
    if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        return len(_non_empty_text_series(series)) == 0
    return False


def _detect_outliers_iqr(series: pd.Series) -> dict[str, Any] | None:
    """Detect potential outliers using the 1.5 * IQR rule on a numeric series."""
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return None

    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return None

    q1 = float(numeric.quantile(0.25))
    q3 = float(numeric.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0 or np.isnan(iqr):
        return None

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outlier_mask = (numeric < lower_bound) | (numeric > upper_bound)
    outlier_count = int(outlier_mask.sum())
    if outlier_count == 0:
        return None

    return {
        "outlier_count": outlier_count,
        "outlier_percentage": round((outlier_count / len(numeric)) * 100, 2),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "min_value": round(float(numeric.min()), 4),
        "max_value": round(float(numeric.max()), 4),
    }


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a comprehensive data quality report for a DataFrame."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    total_cells = row_count * col_count

    rename_map = build_column_rename_map(df.columns)
    duplicate_rows = int(df.duplicated().sum())

    missing_columns: list[dict[str, Any]] = []
    empty_columns: list[str] = []
    inconsistent_column_names: list[dict[str, str]] = []
    incorrect_data_types: list[dict[str, str]] = []
    outlier_columns: list[dict[str, Any]] = []
    column_profiles: list[dict[str, Any]] = []

    total_missing_cells = 0

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        null_count = int(series.isna().sum())
        total_missing_cells += null_count
        null_pct = round((null_count / row_count) * 100, 2) if row_count > 0 else 0.0
        non_null_count = row_count - null_count
        unique_count = int(series.nunique(dropna=True))

        if null_count > 0:
            missing_columns.append(
                {
                    "column": col_name,
                    "missing_count": null_count,
                    "missing_percentage": null_pct,
                }
            )

        is_empty = is_effectively_empty(series)
        if is_empty:
            empty_columns.append(col_name)

        suggested_name = rename_map[col_name]
        if col_name != suggested_name or not _SNAKE_CASE_PATTERN.match(col_name):
            inconsistent_column_names.append(
                {
                    "current_name": col_name,
                    "suggested_name": suggested_name,
                }
            )

        recommended_type: str | None = None
        if not is_empty:
            if infer_numeric_series(series) is not None:
                recommended_type = "numeric"
            elif infer_datetime_series(series) is not None:
                recommended_type = "datetime"

        if recommended_type is not None:
            incorrect_data_types.append(
                {
                    "column": col_name,
                    "current_dtype": str(series.dtype),
                    "recommended_type": recommended_type,
                }
            )

        outlier_info = _detect_outliers_iqr(series)
        if outlier_info is not None:
            outlier_columns.append({"column": col_name, **outlier_info})

        sample_values = [str(v) for v in series.dropna().head(3).tolist()]
        column_profiles.append(
            {
                "column": col_name,
                "dtype": str(series.dtype),
                "non_null_count": non_null_count,
                "missing_count": null_count,
                "missing_percentage": null_pct,
                "unique_count": unique_count,
                "is_empty": is_empty,
                "recommended_type": recommended_type,
                "sample_values": sample_values,
            }
        )

    missing_pct_overall = (
        round((total_missing_cells / total_cells) * 100, 2) if total_cells > 0 else 0.0
    )
    duplicate_pct = round((duplicate_rows / row_count) * 100, 2) if row_count > 0 else 0.0

    # Transparent heuristic score (0-100) reflecting detected quality issues
    quality_score = 100.0
    quality_score -= min(missing_pct_overall * 1.5, 35.0)
    quality_score -= min(duplicate_pct * 1.5, 25.0)
    quality_score -= min(len(empty_columns) * 8.0, 20.0)
    quality_score -= min(len(incorrect_data_types) * 5.0, 15.0)
    quality_score -= min(len(inconsistent_column_names) * 1.5, 10.0)
    quality_score = round(max(0.0, quality_score), 1)

    return {
        "summary": {
            "row_count": row_count,
            "column_count": col_count,
            "total_missing_cells": total_missing_cells,
            "missing_percentage": missing_pct_overall,
            "duplicate_rows": duplicate_rows,
            "duplicate_percentage": duplicate_pct,
            "empty_columns_count": len(empty_columns),
            "inconsistent_column_names_count": len(inconsistent_column_names),
            "incorrect_data_types_count": len(incorrect_data_types),
            "outlier_columns_count": len(outlier_columns),
            "quality_score": quality_score,
        },
        "issues": {
            "missing_values": missing_columns,
            "duplicate_rows": duplicate_rows,
            "empty_columns": empty_columns,
            "inconsistent_column_names": inconsistent_column_names,
            "incorrect_data_types": incorrect_data_types,
            "potential_outliers": outlier_columns,
        },
        "columns": column_profiles,
    }


def profile_dataset(
    dataset_id: str,
    version: Literal["original", "cleaned"] = "original",
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Load a stored dataset and return its full data quality report."""
    df, metadata, _ = load_dataset_dataframe(
        dataset_id=dataset_id,
        version=version,
        data_dir=data_dir,
        settings=settings,
    )
    report = profile_dataframe(df)
    return {
        "dataset_id": metadata["dataset_id"],
        "original_filename": metadata["original_filename"],
        "version": version,
        "has_cleaned_copy": bool(metadata.get("has_cleaned_copy")),
        **report,
    }
