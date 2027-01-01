"""Tests for Phase 2: file upload validation, profiling, cleaning, and API routes."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services.cleaning_service import CleaningOptions, apply_cleaning, preview_cleaning
from app.services.file_service import (
    FileValidationError,
    get_dataset_preview,
    load_dataframe_from_bytes,
    save_uploaded_dataset,
    validate_file_metadata,
)
from app.services.profiling_service import profile_dataframe
from app.utils.config import get_settings


def _make_xlsx_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame into in-memory XLSX bytes using OpenPyXL."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    return buffer.getvalue()


def test_validate_file_metadata_rejects_bad_inputs() -> None:
    """File validator should reject bad extensions, empty files, and oversized files."""
    assert validate_file_metadata("sales.CSV", 1024, max_size_mb=5) == ".csv"
    assert validate_file_metadata("report.xlsx", 2048, max_size_mb=5) == ".xlsx"

    for bad_args in [
        ("notes.txt", 100, 5),
        ("empty.csv", 0, 5),
        ("huge.csv", 6 * 1024 * 1024, 5),
        ("", 100, 5),
    ]:
        try:
            validate_file_metadata(*bad_args)
            raise AssertionError(f"Expected FileValidationError for {bad_args}")
        except FileValidationError:
            pass


def test_load_dataframe_rejects_empty_and_over_limit_rows() -> None:
    """Parser should reject header-only CSVs, invalid files, and excessive row counts."""
    try:
        load_dataframe_from_bytes(b"col_a,col_b\n", ".csv", max_rows=100)
        raise AssertionError("Expected FileValidationError for header-only CSV")
    except FileValidationError:
        pass

    csv_bytes = b"a,b\n1,2\n3,4\n5,6\n"
    try:
        load_dataframe_from_bytes(csv_bytes, ".csv", max_rows=2)
        raise AssertionError("Expected FileValidationError when exceeding max_rows")
    except FileValidationError:
        pass


def test_upload_csv_and_xlsx_preserves_original_and_previews(tmp_path: Path) -> None:
    """Uploading CSV and XLSX should store metadata, preserve raw bytes, and preview rows."""
    csv_rows = "\n".join(["Order ID,Amount"] + [f"{i},{i * 10}" for i in range(1, 26)])
    result = save_uploaded_dataset(
        filename="../../sales_2026.csv",
        content=csv_rows.encode("utf-8"),
        preview_rows=15,
        data_dir=tmp_path,
    )

    assert result["original_filename"] == "sales_2026.csv"
    assert result["row_count"] == 25
    assert result["column_count"] == 2
    assert result["preview_row_count"] == 15
    assert len(result["preview"]) == 15
    assert (tmp_path / result["dataset_id"] / "original.csv").exists()

    xlsx_df = pd.DataFrame({"Product": ["Widget", "Gadget"], "Revenue": [100.0, 250.5]})
    xlsx_res = save_uploaded_dataset(
        filename="products.xlsx",
        content=_make_xlsx_bytes(xlsx_df),
        preview_rows=10,
        data_dir=tmp_path,
    )
    assert xlsx_res["row_count"] == 2
    assert xlsx_res["preview"][0]["Product"] == "Widget"


def test_profile_dataframe_detects_all_quality_issues() -> None:
    """Profiler should detect missing values, duplicates, types, names, empty cols, outliers."""
    df = pd.DataFrame(
        {
            "Order Date": ["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"],
            "Revenue ($)": ["$100.00", "$110.00", "$110.00", "$105.00", "$120.00", None],
            "Units": [10, 11, 11, 12, 13, 500],
            "Empty Notes": [None, None, None, None, None, None],
        }
    )

    report = profile_dataframe(df)
    summary = report["summary"]
    issues = report["issues"]

    assert summary["duplicate_rows"] == 1
    assert summary["empty_columns_count"] == 1
    assert "Empty Notes" in issues["empty_columns"]
    assert summary["inconsistent_column_names_count"] == 4
    assert len(issues["missing_values"]) >= 1

    recommended = {item["column"]: item["recommended_type"] for item in issues["incorrect_data_types"]}
    assert recommended["Order Date"] == "datetime"
    assert recommended["Revenue ($)"] == "numeric"

    outlier_cols = {item["column"]: item["outlier_count"] for item in issues["potential_outliers"]}
    assert outlier_cols["Units"] == 1


def test_cleaning_preview_and_apply_preserves_original_dataset(tmp_path: Path) -> None:
    """Previewing should not write files; applying should create a cleaned copy alongside original."""
    raw_csv = (
        "Order Date,Revenue ($),Units,Empty Col\n"
        "2026-01-01, $100.00 ,10,\n"
        "2026-01-01, $100.00 ,10,\n"
        "2026-01-02,$120.00,12,\n"
        "2026-01-03,$115.00,11,\n"
        "2026-01-04,,500,\n"
    ).encode("utf-8")

    uploaded = save_uploaded_dataset("messy_sales.csv", raw_csv, data_dir=tmp_path)
    dataset_id = uploaded["dataset_id"]
    dataset_dir = tmp_path / dataset_id

    preview_res = preview_cleaning(dataset_id, data_dir=tmp_path)
    assert preview_res["mode"] == "preview_only"
    assert preview_res["summary"]["duplicates_removed"] == 1
    assert "empty_col" in preview_res["summary"]["dropped_empty_columns"]
    assert preview_res["summary"]["after_shape"]["rows"] == 4
    assert not (dataset_dir / "cleaned.csv").exists()

    opts = CleaningOptions(
        missing_numeric_strategy="median",
        outlier_strategy="cap_iqr",
    )
    applied_res = apply_cleaning(dataset_id, options=opts, data_dir=tmp_path)
    assert applied_res["mode"] == "applied"
    assert applied_res["original_preserved"] is True
    assert (dataset_dir / "cleaned.csv").exists()
    assert (dataset_dir / "original.csv").read_bytes() == raw_csv

    original_view = get_dataset_preview(dataset_id, version="original", data_dir=tmp_path)
    cleaned_view = get_dataset_preview(dataset_id, version="cleaned", data_dir=tmp_path)
    assert original_view["row_count"] == 5
    assert original_view["column_count"] == 4
    assert cleaned_view["row_count"] == 4
    assert cleaned_view["column_count"] == 3


def test_phase2_api_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """FastAPI Phase 2 endpoints should handle upload, preview, profile, clean preview & apply."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()

    try:
        client = TestClient(app)

        # Bad extension -> 400
        bad_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        assert bad_resp.status_code == 400

        # Valid CSV upload -> 201
        csv_payload = (
            b"Customer Name,Total Spend,Unused\n"
            b" Alice ,$50.00,\n"
            b" Alice ,$50.00,\n"
            b"Bob,$75.50,\n"
        )
        upload_resp = client.post(
            "/api/v1/datasets/upload?preview_rows=10",
            files={"file": ("customers.csv", csv_payload, "text/csv")},
        )
        assert upload_resp.status_code == 201
        dataset_id = upload_resp.json()["dataset_id"]

        # Profile original
        profile_resp = client.get(f"/api/v1/datasets/{dataset_id}/profile")
        assert profile_resp.status_code == 200
        assert profile_resp.json()["summary"]["duplicate_rows"] == 1

        # Clean preview before applying
        clean_preview_resp = client.post(f"/api/v1/datasets/{dataset_id}/clean/preview")
        assert clean_preview_resp.status_code == 200
        assert clean_preview_resp.json()["summary"]["after_shape"] == {"rows": 2, "columns": 2}

        # Apply cleaning
        clean_apply_resp = client.post(f"/api/v1/datasets/{dataset_id}/clean/apply")
        assert clean_apply_resp.status_code == 200
        assert clean_apply_resp.json()["cleaned_file"] == "cleaned.csv"

        # Preview cleaned version
        cleaned_preview = client.get(
            f"/api/v1/datasets/{dataset_id}/preview?version=cleaned&rows=10"
        )
        assert cleaned_preview.status_code == 200
        assert cleaned_preview.json()["row_count"] == 2

        # Unknown dataset -> 404
        missing_resp = client.get("/api/v1/datasets/ds_000000000000/preview")
        assert missing_resp.status_code == 404
    finally:
        get_settings.cache_clear()
