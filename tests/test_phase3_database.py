"""Tests for Phase 3: MySQL URL/error handling, table creation, duplicate safety, and schema inspection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import BigInteger, Boolean, DateTime, Float, String, Text, create_engine

from app.api.routes import get_optional_engine
from app.database.connection import (
    DatabaseConnectionError,
    build_mysql_url,
    check_database_connection,
    format_db_error,
)
from app.database.schema_manager import (
    TableExistsError,
    TableNotFoundError,
    get_table_schema,
    infer_sqlalchemy_types,
    list_tables_and_schemas,
    store_dataset_in_database,
)
from app.main import app
from app.services.cleaning_service import apply_cleaning
from app.services.file_service import save_uploaded_dataset
from app.utils.config import Settings, get_settings
from app.utils.security import sanitize_table_name


def test_build_mysql_url_and_secret_redaction() -> None:
    """URL builder should select read-only user when requested and never leak passwords in errors."""
    settings = Settings(
        _env_file=None,
        DB_HOST="localhost",
        DB_PORT=3306,
        DB_NAME="analytics_db",
        DB_USER="rw_user",
        DB_PASSWORD="SuperSecretPassword!@#",
        DB_READONLY_USER="ro_user",
        DB_READONLY_PASSWORD="ReadOnlySecret!99",
    )

    rw_url, is_ro_1 = build_mysql_url(settings, readonly=False)
    ro_url, is_ro_2 = build_mysql_url(settings, readonly=True)

    assert is_ro_1 is False
    assert rw_url.username == "rw_user"
    assert is_ro_2 is True
    assert ro_url.username == "ro_user"

    err_msg = format_db_error(
        RuntimeError("Access denied for password SuperSecretPassword!@# and ReadOnlySecret!99"),
        settings,
    )
    assert "SuperSecretPassword!@#" not in err_msg
    assert "ReadOnlySecret!99" not in err_msg
    assert "Access Denied" in err_msg


def test_format_db_error_messages() -> None:
    """Common MySQL failures should produce actionable user-friendly messages."""
    settings = Settings(_env_file=None, DB_HOST="127.0.0.1", DB_PORT=3306, DB_NAME="sales_db")

    unknown_db = format_db_error(RuntimeError("(1049, \"Unknown database 'sales_db'\")"), settings)
    refused = format_db_error(RuntimeError("(2003, \"Can't connect to MySQL server\")"), settings)

    assert "does not exist" in unknown_db
    assert "Cannot connect to MySQL" in refused


def test_sanitize_table_name_and_dtype_inference() -> None:
    """Table names and Pandas dtypes should map cleanly to SQL identifiers and types."""
    assert sanitize_table_name("2026 Sales Report (Final).csv") == "tbl_2026_sales_report_final"

    df = pd.DataFrame(
        {
            "id": [1, 2],
            "amount": [12.5, 99.0],
            "active": [True, False],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "category": ["Electronics", "Books"],
            "notes": ["short", "x" * 300],
        }
    )
    types = infer_sqlalchemy_types(df)
    assert isinstance(types["id"], BigInteger)
    assert isinstance(types["amount"], Float)
    assert isinstance(types["active"], Boolean)
    assert isinstance(types["order_date"], DateTime)
    assert isinstance(types["category"], String)
    assert isinstance(types["notes"], Text)


def test_store_dataset_duplicate_handling_and_schema_inspection(tmp_path: Path) -> None:
    """Storing cleaned datasets should create tables, avoid overwrites, and expose schemas."""
    db_file = tmp_path / "test_phase3.db"
    engine = create_engine(f"sqlite:///{db_file}", future=True)

    try:
        conn_info = check_database_connection(engine=engine)
        assert conn_info["connected"] is True

        csv_bytes = (
            b"Order Date,Product Name,Revenue,Units\n"
            b"2026-01-01,Laptop,$1200.00,2\n"
            b"2026-01-02,Mouse,$25.50,5\n"
        )
        uploaded = save_uploaded_dataset("sales_q1.csv", csv_bytes, data_dir=tmp_path)
        dataset_id = uploaded["dataset_id"]
        apply_cleaning(dataset_id, data_dir=tmp_path)

        # First store -> creates `sales_q1`
        first = store_dataset_in_database(
            dataset_id=dataset_id,
            version="cleaned",
            data_dir=tmp_path,
            engine=engine,
        )
        assert first["table_name"] == "sales_q1"
        assert first["rows_inserted"] == 2
        assert first["auto_renamed"] is False

        # Second store with auto_rename -> creates `sales_q1_2`
        second = store_dataset_in_database(
            dataset_id=dataset_id,
            version="cleaned",
            table_name="sales_q1",
            if_exists="auto_rename",
            data_dir=tmp_path,
            engine=engine,
        )
        assert second["table_name"] == "sales_q1_2"
        assert second["auto_renamed"] is True

        # Third store with if_exists='fail' -> raises TableExistsError
        try:
            store_dataset_in_database(
                dataset_id=dataset_id,
                version="cleaned",
                table_name="sales_q1",
                if_exists="fail",
                data_dir=tmp_path,
                engine=engine,
            )
            raise AssertionError("Expected TableExistsError when table already exists")
        except TableExistsError:
            pass

        # System table name should be protected
        protected = store_dataset_in_database(
            dataset_id=dataset_id,
            version="cleaned",
            table_name="datapilot_datasets",
            data_dir=tmp_path,
            engine=engine,
        )
        assert protected["table_name"] == "datapilot_datasets_data"

        # List tables hides internal metadata table by default
        tables = list_tables_and_schemas(engine=engine)
        table_names = [t["table_name"] for t in tables]
        assert "sales_q1" in table_names
        assert "sales_q1_2" in table_names
        assert "datapilot_datasets" not in table_names

        schema = get_table_schema("sales_q1", engine=engine)
        assert schema["row_count"] == 2
        col_names = [c["name"] for c in schema["columns"]]
        assert col_names == ["order_date", "product_name", "revenue", "units"]

        try:
            get_table_schema("does_not_exist", engine=engine)
            raise AssertionError("Expected TableNotFoundError")
        except TableNotFoundError:
            pass
    finally:
        engine.dispose()


def test_phase3_api_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """FastAPI Phase 3 endpoints should load datasets, handle conflicts, and return schemas."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()

    db_file = tmp_path / "api_phase3.db"
    engine = create_engine(f"sqlite:///{db_file}", future=True)
    app.dependency_overrides[get_optional_engine] = lambda: engine

    try:
        client = TestClient(app)

        status_resp = client.get("/api/v1/database/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["connected"] is True

        csv_bytes = b"Region,Sales\nNorth,150\nSouth,220\n"
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("regional_sales.csv", csv_bytes, "text/csv")},
        )
        dataset_id = upload_resp.json()["dataset_id"]

        clean_resp = client.post(f"/api/v1/datasets/{dataset_id}/clean/apply")
        assert clean_resp.status_code == 200

        load_resp = client.post(
            f"/api/v1/database/datasets/{dataset_id}/load",
            json={"version": "cleaned", "table_name": "regional_sales"},
        )
        assert load_resp.status_code == 201
        assert load_resp.json()["table_name"] == "regional_sales"
        assert load_resp.json()["rows_inserted"] == 2

        conflict_resp = client.post(
            f"/api/v1/database/datasets/{dataset_id}/load",
            json={"version": "cleaned", "table_name": "regional_sales", "if_exists": "fail"},
        )
        assert conflict_resp.status_code == 409

        tables_resp = client.get("/api/v1/database/tables")
        assert tables_resp.status_code == 200
        assert tables_resp.json()["table_count"] == 1

        schema_resp = client.get("/api/v1/database/tables/regional_sales/schema")
        assert schema_resp.status_code == 200
        assert schema_resp.json()["column_count"] == 2

        missing_schema_resp = client.get("/api/v1/database/tables/unknown_tbl/schema")
        assert missing_schema_resp.status_code == 404
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        engine.dispose()


def test_unreachable_database_raises_clear_error() -> None:
    """Testing connection against an invalid port should raise DatabaseConnectionError."""
    bad_engine = create_engine("sqlite:///:memory:", future=True)
    bad_engine.dispose()
    # Force an invalid dialect/host engine or unreachable MySQL port to verify error handling
    settings = Settings(
        _env_file=None,
        DB_HOST="127.0.0.1",
        DB_PORT=59999,
        DB_NAME="missing_db",
        DB_USER="bad_user",
        DB_PASSWORD="secret_password_123",
    )
    try:
        check_database_connection(settings=settings)
        raise AssertionError("Expected DatabaseConnectionError for unreachable MySQL port")
    except DatabaseConnectionError as exc:
        assert "secret_password_123" not in str(exc)
