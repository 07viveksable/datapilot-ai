"""CSV and Excel file upload validation, storage, and preview service.

Preserves the original uploaded file untouched and provides JSON-safe row
previews with configurable size and row-count guardrails.
"""

from __future__ import annotations

import io
import json
import math
import uuid
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from app.utils.config import Settings, get_settings
from app.utils.security import sanitize_filename, validate_dataset_id

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
DEFAULT_PREVIEW_ROWS = 15
MIN_PREVIEW_ROWS = 1
MAX_PREVIEW_ROWS = 100


class FileValidationError(ValueError):
    """Raised when an uploaded file fails validation or cannot be parsed."""


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a requested dataset ID or cleaned copy does not exist."""


def validate_file_metadata(filename: str, file_size_bytes: int, max_size_mb: int) -> str:
    """Validate upload filename, extension, non-empty content, and max byte size."""
    if not filename or not filename.strip():
        raise FileValidationError("A valid filename is required.")

    extension = Path(filename.strip()).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise FileValidationError(
            f"Unsupported file type '{extension or 'none'}'. Allowed formats: {allowed}."
        )

    if file_size_bytes <= 0:
        raise FileValidationError("The uploaded file is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        raise FileValidationError(
            f"File size exceeds the maximum allowed limit of {max_size_mb} MB."
        )

    return extension


def load_dataframe_from_bytes(
    content: bytes,
    extension: str,
    max_rows: int,
) -> pd.DataFrame:
    """Parse CSV or XLSX bytes into a Pandas DataFrame with row-count validation."""
    if not content:
        raise FileValidationError("The uploaded file is empty.")

    ext = extension.lower()
    if ext == ".csv":
        df = _read_csv_bytes(content)
    elif ext == ".xlsx":
        df = _read_excel_bytes(content)
    else:
        raise FileValidationError(f"Unsupported file extension: {extension}")

    if df.empty or len(df.columns) == 0:
        raise FileValidationError(
            "The uploaded file contains no data rows or columns."
        )

    if len(df) > max_rows:
        raise FileValidationError(
            f"Dataset has {len(df):,} rows, which exceeds the limit of {max_rows:,} rows."
        )

    return df


def _read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Read CSV bytes using UTF-8 (with BOM support) and fallback to Latin-1."""
    last_decode_error: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(content), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_decode_error = exc
        except pd.errors.EmptyDataError as exc:
            raise FileValidationError("The CSV file is empty or has no header row.") from exc
        except pd.errors.ParserError as exc:
            raise FileValidationError(
                f"Could not parse the CSV file cleanly: {exc}"
            ) from exc

    raise FileValidationError(
        f"Unable to decode CSV text encoding: {last_decode_error}"
    )


def _read_excel_bytes(content: bytes) -> pd.DataFrame:
    """Read the first sheet of an XLSX workbook via OpenPyXL."""
    try:
        return pd.read_excel(io.BytesIO(content), engine="openpyxl")
    except Exception as exc:
        raise FileValidationError(
            f"Could not read the Excel (.xlsx) file. Ensure it is a valid workbook. ({exc})"
        ) from exc


def dataframe_to_preview_records(
    df: pd.DataFrame,
    rows: int = DEFAULT_PREVIEW_ROWS,
) -> list[dict[str, Any]]:
    """Convert the top N rows of a DataFrame into JSON-safe dictionaries."""
    clamped_rows = max(MIN_PREVIEW_ROWS, min(rows, MAX_PREVIEW_ROWS))
    subset = df.head(clamped_rows)
    records: list[dict[str, Any]] = []

    for row_idx in range(len(subset)):
        row_dict: dict[str, Any] = {}
        for col in subset.columns:
            col_key = str(col)
            row_dict[col_key] = to_json_safe(subset.iloc[row_idx][col])
        records.append(row_dict)

    return records


def to_json_safe(value: Any) -> Any:
    """Convert Pandas/NumPy/SQL scalar values into JSON-serializable Python types."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _dataset_folder(dataset_id: str, data_dir: Path) -> Path:
    """Resolve the verified local directory for a dataset ID."""
    safe_id = validate_dataset_id(dataset_id)
    return data_dir / safe_id


def _load_metadata(dataset_dir: Path) -> dict[str, Any]:
    """Load dataset metadata JSON from a dataset folder."""
    meta_path = dataset_dir / "metadata.json"
    if not meta_path.exists():
        raise DatasetNotFoundError("Dataset not found.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def save_metadata(dataset_dir: Path, metadata: dict[str, Any]) -> None:
    """Persist dataset metadata JSON to disk."""
    meta_path = dataset_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def save_uploaded_dataset(
    filename: str,
    content: bytes,
    preview_rows: int = DEFAULT_PREVIEW_ROWS,
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate an uploaded CSV/XLSX file, preserve the original, and return summary + preview."""
    cfg = settings or get_settings()
    target_root = data_dir or cfg.DATA_DIR

    file_size_bytes = len(content)
    extension = validate_file_metadata(filename, file_size_bytes, cfg.MAX_UPLOAD_SIZE_MB)
    df = load_dataframe_from_bytes(content, extension, cfg.MAX_UPLOAD_ROWS)

    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    safe_name = sanitize_filename(filename)
    dataset_dir = target_root / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Preserve the exact original uploaded dataset untouched
    original_path = dataset_dir / f"original{extension}"
    original_path.write_bytes(content)

    metadata: dict[str, Any] = {
        "dataset_id": dataset_id,
        "original_filename": safe_name,
        "extension": extension,
        "file_size_bytes": file_size_bytes,
        "file_size_kb": round(file_size_bytes / 1024, 2),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(col) for col in df.columns],
        "uploaded_at": datetime.now(UTC).isoformat(),
        "original_file": original_path.name,
        "has_cleaned_copy": False,
        "cleaned_file": None,
        "cleaned_row_count": None,
        "cleaned_column_count": None,
    }
    save_metadata(dataset_dir, metadata)

    return {
        **metadata,
        "preview_row_count": min(len(df), max(MIN_PREVIEW_ROWS, min(preview_rows, MAX_PREVIEW_ROWS))),
        "preview": dataframe_to_preview_records(df, rows=preview_rows),
    }


def load_dataset_dataframe(
    dataset_id: str,
    version: Literal["original", "cleaned"] = "original",
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Load the original or cleaned DataFrame and metadata for a stored dataset."""
    cfg = settings or get_settings()
    target_root = data_dir or cfg.DATA_DIR
    try:
        dataset_dir = _dataset_folder(dataset_id, target_root)
    except ValueError as exc:
        raise DatasetNotFoundError(str(exc)) from exc

    metadata = _load_metadata(dataset_dir)

    if version == "cleaned":
        cleaned_name = metadata.get("cleaned_file")
        if not metadata.get("has_cleaned_copy") or not cleaned_name:
            raise DatasetNotFoundError(
                "No cleaned copy exists for this dataset yet. Apply cleaning first."
            )
        df = pd.read_csv(dataset_dir / cleaned_name, encoding="utf-8-sig")
        return df, metadata, dataset_dir

    original_path = dataset_dir / metadata["original_file"]
    if not original_path.exists():
        raise DatasetNotFoundError("Original dataset file is missing.")

    df = load_dataframe_from_bytes(
        original_path.read_bytes(),
        metadata["extension"],
        cfg.MAX_UPLOAD_ROWS,
    )
    return df, metadata, dataset_dir


def get_dataset_preview(
    dataset_id: str,
    rows: int = DEFAULT_PREVIEW_ROWS,
    version: Literal["original", "cleaned"] = "original",
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Return dataset metadata and the first N rows for previewing."""
    df, metadata, _ = load_dataset_dataframe(
        dataset_id=dataset_id,
        version=version,
        data_dir=data_dir,
        settings=settings,
    )
    preview = dataframe_to_preview_records(df, rows=rows)
    return {
        "dataset_id": metadata["dataset_id"],
        "original_filename": metadata["original_filename"],
        "version": version,
        "file_size_bytes": metadata["file_size_bytes"],
        "file_size_kb": metadata["file_size_kb"],
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(col) for col in df.columns],
        "has_cleaned_copy": bool(metadata.get("has_cleaned_copy")),
        "preview_row_count": len(preview),
        "preview": preview,
    }


def list_uploaded_datasets(
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """List metadata summaries for all uploaded datasets (newest first)."""
    cfg = settings or get_settings()
    target_root = data_dir or cfg.DATA_DIR
    if not target_root.exists():
        return []

    datasets: list[dict[str, Any]] = []
    for entry in target_root.iterdir():
        if not entry.is_dir():
            continue
        meta_file = entry / "metadata.json"
        if not meta_file.exists():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            datasets.append(meta)
        except Exception:
            continue

    datasets.sort(key=lambda item: str(item.get("uploaded_at", "")), reverse=True)
    return datasets
