"""Non-destructive data cleaning service.

Allows users to preview all cleaning operations before applying them, and
always preserves the original uploaded dataset by saving changes to a separate
cleaned copy.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.services.file_service import (
    DEFAULT_PREVIEW_ROWS,
    dataframe_to_preview_records,
    load_dataset_dataframe,
    save_metadata,
)
from app.services.profiling_service import (
    build_column_rename_map,
    infer_datetime_series,
    infer_numeric_series,
    is_effectively_empty,
)
from app.utils.config import Settings


class CleaningOptions(BaseModel):
    """User-configurable cleaning operations with safe non-destructive defaults."""

    standardize_column_names: bool = True
    drop_empty_columns: bool = True
    trim_whitespace: bool = True
    remove_duplicates: bool = True
    convert_dtypes: bool = True
    missing_numeric_strategy: Literal["keep", "median", "mean", "zero", "drop_rows"] = "keep"
    missing_categorical_strategy: Literal["keep", "mode", "unknown", "drop_rows"] = "keep"
    outlier_strategy: Literal["keep", "cap_iqr"] = "keep"
    preview_rows: int = Field(default=DEFAULT_PREVIEW_ROWS, ge=1, le=100)


def _run_cleaning_pipeline(
    df: pd.DataFrame,
    options: CleaningOptions,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute cleaning operations on a deep copy of `df` and build an audit summary."""
    working = df.copy(deep=True)
    before_rows, before_cols = int(len(working)), int(len(working.columns))
    operations: list[dict[str, Any]] = []

    renamed_columns: dict[str, str] = {}
    if options.standardize_column_names:
        candidate_map = build_column_rename_map(working.columns)
        renamed_columns = {
            old: new for old, new in candidate_map.items() if old != new
        }
        working.columns = [candidate_map[str(col)] for col in working.columns]
        if renamed_columns:
            operations.append(
                {
                    "operation": "standardize_column_names",
                    "count": len(renamed_columns),
                    "details": renamed_columns,
                }
            )

    trimmed_columns: list[str] = []
    if options.trim_whitespace:
        for col in working.columns:
            series = working[col]
            if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
                if pd.api.types.is_bool_dtype(series):
                    continue
                # Preserve nulls while stripping leading/trailing whitespace on text cells
                non_null_mask = series.notna()
                if non_null_mask.any():
                    stripped = series.astype("string").str.strip()
                    normalized = stripped.replace("", pd.NA)
                    if not normalized.equals(series.astype("string")):
                        trimmed_columns.append(str(col))
                    working[col] = normalized
        if trimmed_columns:
            operations.append(
                {
                    "operation": "trim_whitespace",
                    "count": len(trimmed_columns),
                    "details": trimmed_columns,
                }
            )

    dropped_empty_columns: list[str] = []
    if options.drop_empty_columns:
        dropped_empty_columns = [
            str(col) for col in working.columns if is_effectively_empty(working[col])
        ]
        if dropped_empty_columns:
            working = working.drop(columns=dropped_empty_columns)
            operations.append(
                {
                    "operation": "drop_empty_columns",
                    "count": len(dropped_empty_columns),
                    "details": dropped_empty_columns,
                }
            )

    converted_types: list[dict[str, str]] = []
    if options.convert_dtypes:
        for col in working.columns:
            series = working[col]
            original_dtype = str(series.dtype)
            numeric_series = infer_numeric_series(series)
            if numeric_series is not None:
                working[col] = numeric_series
                converted_types.append(
                    {
                        "column": str(col),
                        "from_dtype": original_dtype,
                        "to_dtype": str(numeric_series.dtype),
                    }
                )
                continue

            datetime_series = infer_datetime_series(series)
            if datetime_series is not None:
                working[col] = datetime_series
                converted_types.append(
                    {
                        "column": str(col),
                        "from_dtype": original_dtype,
                        "to_dtype": str(datetime_series.dtype),
                    }
                )
        if converted_types:
            operations.append(
                {
                    "operation": "convert_dtypes",
                    "count": len(converted_types),
                    "details": converted_types,
                }
            )

    duplicates_removed = 0
    if options.remove_duplicates:
        dup_count = int(working.duplicated().sum())
        if dup_count > 0:
            working = working.drop_duplicates().reset_index(drop=True)
            duplicates_removed = dup_count
            operations.append(
                {
                    "operation": "remove_duplicates",
                    "count": duplicates_removed,
                    "details": f"Removed {duplicates_removed} exact duplicate row(s).",
                }
            )

    missing_handled, rows_dropped_missing = _apply_missing_strategies(working, options)
    if rows_dropped_missing > 0:
        working = working.dropna(
            subset=_columns_for_row_drop(working, options)
        ).reset_index(drop=True)

    if missing_handled or rows_dropped_missing > 0:
        operations.append(
            {
                "operation": "handle_missing_values",
                "count": sum(missing_handled.values()) + rows_dropped_missing,
                "details": {
                    "cells_filled": missing_handled,
                    "rows_dropped": rows_dropped_missing,
                },
            }
        )

    capped_outliers: dict[str, int] = {}
    if options.outlier_strategy == "cap_iqr":
        capped_outliers = _cap_outliers_iqr(working)
        if capped_outliers:
            operations.append(
                {
                    "operation": "cap_outliers_iqr",
                    "count": sum(capped_outliers.values()),
                    "details": capped_outliers,
                }
            )

    after_rows, after_cols = int(len(working)), int(len(working.columns))
    summary = {
        "before_shape": {"rows": before_rows, "columns": before_cols},
        "after_shape": {"rows": after_rows, "columns": after_cols},
        "renamed_columns": renamed_columns,
        "dropped_empty_columns": dropped_empty_columns,
        "converted_types": converted_types,
        "duplicates_removed": duplicates_removed,
        "rows_dropped_missing": rows_dropped_missing,
        "missing_cells_filled": missing_handled,
        "outliers_capped": capped_outliers,
        "operations_count": len(operations),
        "operations": operations,
    }
    return working, summary


def _columns_for_row_drop(df: pd.DataFrame, options: CleaningOptions) -> list[str]:
    """Return columns whose null rows should be dropped based on selected strategies."""
    cols_to_check: list[str] = []
    for col in df.columns:
        series = df[col]
        is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        if is_num and options.missing_numeric_strategy == "drop_rows":
            cols_to_check.append(str(col))
        elif not is_num and options.missing_categorical_strategy == "drop_rows":
            cols_to_check.append(str(col))
    return cols_to_check


def _apply_missing_strategies(
    df: pd.DataFrame,
    options: CleaningOptions,
) -> tuple[dict[str, int], int]:
    """Fill missing values per column strategy and count rows eligible for drop."""
    filled_counts: dict[str, int] = {}
    drop_cols = _columns_for_row_drop(df, options)
    rows_to_drop = int(df[drop_cols].isna().any(axis=1).sum()) if drop_cols else 0

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        if missing_count == 0:
            continue

        is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        if is_num:
            strategy = options.missing_numeric_strategy
            if strategy in ("keep", "drop_rows"):
                continue
            if strategy == "median":
                fill_val = series.median()
            elif strategy == "mean":
                fill_val = series.mean()
            else:
                fill_val = 0
            if pd.notna(fill_val):
                df[col] = series.fillna(fill_val)
                filled_counts[str(col)] = missing_count
        else:
            strategy = options.missing_categorical_strategy
            if strategy in ("keep", "drop_rows"):
                continue
            if pd.api.types.is_datetime64_any_dtype(series):
                continue
            if strategy == "mode":
                modes = series.dropna().mode()
                if len(modes) == 0:
                    continue
                fill_val = modes.iloc[0]
            else:
                fill_val = "Unknown"
            df[col] = series.fillna(fill_val)
            filled_counts[str(col)] = missing_count

    return filled_counts, rows_to_drop


def _cap_outliers_iqr(df: pd.DataFrame) -> dict[str, int]:
    """Cap extreme numeric outliers to 1.5 * IQR bounds in place on the copy."""
    capped: dict[str, int] = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            continue
        non_null = series.dropna()
        if len(non_null) < 4:
            continue
        q1 = float(non_null.quantile(0.25))
        q3 = float(non_null.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((non_null < lower) | (non_null > upper)).sum())
        if outlier_count > 0:
            df[col] = series.clip(lower=lower, upper=upper)
            capped[str(col)] = outlier_count
    return capped


def preview_cleaning(
    dataset_id: str,
    options: CleaningOptions | None = None,
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Preview cleaning operations on the original dataset without saving changes."""
    opts = options or CleaningOptions()
    original_df, metadata, _ = load_dataset_dataframe(
        dataset_id=dataset_id,
        version="original",
        data_dir=data_dir,
        settings=settings,
    )
    cleaned_df, summary = _run_cleaning_pipeline(original_df, opts)
    return {
        "dataset_id": metadata["dataset_id"],
        "original_filename": metadata["original_filename"],
        "mode": "preview_only",
        "original_preserved": True,
        "options_used": opts.model_dump(),
        "summary": summary,
        "columns": [str(col) for col in cleaned_df.columns],
        "preview": dataframe_to_preview_records(cleaned_df, rows=opts.preview_rows),
    }


def apply_cleaning(
    dataset_id: str,
    options: CleaningOptions | None = None,
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Apply cleaning operations to a copy of the original dataset and persist `cleaned.csv`."""
    opts = options or CleaningOptions()
    original_df, metadata, dataset_dir = load_dataset_dataframe(
        dataset_id=dataset_id,
        version="original",
        data_dir=data_dir,
        settings=settings,
    )
    cleaned_df, summary = _run_cleaning_pipeline(original_df, opts)

    cleaned_filename = "cleaned.csv"
    cleaned_path = dataset_dir / cleaned_filename
    cleaned_df.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

    metadata["has_cleaned_copy"] = True
    metadata["cleaned_file"] = cleaned_filename
    metadata["cleaned_row_count"] = int(len(cleaned_df))
    metadata["cleaned_column_count"] = int(len(cleaned_df.columns))
    metadata["cleaned_at"] = datetime.now(UTC).isoformat()
    metadata["cleaning_summary"] = summary
    save_metadata(dataset_dir, metadata)

    return {
        "dataset_id": metadata["dataset_id"],
        "original_filename": metadata["original_filename"],
        "mode": "applied",
        "original_preserved": True,
        "cleaned_file": cleaned_filename,
        "options_used": opts.model_dump(),
        "summary": summary,
        "columns": [str(col) for col in cleaned_df.columns],
        "preview": dataframe_to_preview_records(cleaned_df, rows=opts.preview_rows),
    }
