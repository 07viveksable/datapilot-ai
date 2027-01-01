"""Tests for Phase 5: NL-to-SQL generation, SQLGlot validation, and unsafe SQL rejection.

Uses mock Gemini responses so tests consume zero API quota.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.agents.sql_agent import (
    clear_sql_cache,
    generate_and_validate_sql,
    strip_sql_markdown,
)
from app.api.routes import get_optional_engine, get_optional_gemini_client
from app.database.schema_manager import store_dataset_in_database
from app.main import app
from app.services.file_service import save_uploaded_dataset
from app.utils.config import Settings, get_settings
from app.utils.security import SQLValidationError, validate_and_sanitize_sql

_APPROVED_SCHEMA = {
    "sales": {"order_id", "product", "revenue", "order_date", "customer_id"},
    "customers": {"customer_id", "customer_name", "region"},
}


class _FakeSQLModels:
    def __init__(self, sql_text: str) -> None:
        self.calls: list[dict[str, object]] = []
        self._sql_text = sql_text

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            text=self._sql_text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=55,
                candidates_token_count=20,
                total_tokens=75,
            ),
        )


class _FakeSQLClient:
    def __init__(self, sql_text: str) -> None:
        self.models = _FakeSQLModels(sql_text)


def test_validate_allows_safe_select_and_enforces_limit() -> None:
    """Safe SELECT queries should pass, and row limits must be injected or clamped."""
    res_no_limit = validate_and_sanitize_sql(
        "SELECT product, SUM(revenue) AS total_rev FROM sales GROUP BY product ORDER BY total_rev DESC",
        approved_schema=_APPROVED_SCHEMA,
        max_rows=500,
    )
    assert res_no_limit["is_valid"] is True
    assert res_no_limit["tables_used"] == ["sales"]
    assert res_no_limit["applied_limit"] == 500
    assert res_no_limit["limit_enforced"] is True
    assert "LIMIT 500" in res_no_limit["validated_sql"]

    res_small_limit = validate_and_sanitize_sql(
        "SELECT product, revenue FROM sales ORDER BY revenue DESC LIMIT 10",
        approved_schema=_APPROVED_SCHEMA,
        max_rows=500,
    )
    assert res_small_limit["applied_limit"] == 10
    assert res_small_limit["limit_enforced"] is False
    assert "LIMIT 10" in res_small_limit["validated_sql"]

    res_excessive_limit = validate_and_sanitize_sql(
        "SELECT s.product, c.region FROM sales s JOIN customers c ON s.customer_id = c.customer_id LIMIT 99999",
        approved_schema=_APPROVED_SCHEMA,
        max_rows=500,
    )
    assert res_excessive_limit["applied_limit"] == 500
    assert res_excessive_limit["limit_enforced"] is True
    assert set(res_excessive_limit["tables_used"]) == {"sales", "customers"}


def test_validate_allows_cte_select_queries() -> None:
    """Read-only CTE (WITH ...) queries over approved tables should be permitted."""
    sql = (
        "WITH product_totals AS ("
        "  SELECT product, SUM(revenue) AS total_rev FROM sales GROUP BY product"
        ") "
        "SELECT product, total_rev FROM product_totals ORDER BY total_rev DESC LIMIT 5"
    )
    res = validate_and_sanitize_sql(sql, approved_schema=_APPROVED_SCHEMA, max_rows=500)
    assert res["is_valid"] is True
    assert res["tables_used"] == ["sales"]


def test_validate_rejects_write_ddl_admin_and_unsafe_sql() -> None:
    """All write, DDL, multi-statement, schema-escape, and DoS SQL queries must be rejected."""
    forbidden_queries = [
        "",
        "INSERT INTO sales (product, revenue) VALUES ('X', 100)",
        "UPDATE sales SET revenue = 0",
        "DELETE FROM sales WHERE order_id = 1",
        "DROP TABLE sales",
        "ALTER TABLE sales ADD COLUMN hack VARCHAR(50)",
        "TRUNCATE TABLE sales",
        "CREATE TABLE evil (id INT)",
        "GRANT ALL PRIVILEGES ON *.* TO 'evil'@'%'",
        "SHOW TABLES",
        "USE mysql",
        "SET GLOBAL max_connections = 1",
        "SELECT * FROM sales; DROP TABLE sales",
        "SELECT * FROM mysql.user",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM datapilot_datasets",
        "SELECT secret_column FROM sales",
        "SELECT s.nonexistent FROM sales s",
        "SELECT SLEEP(10) FROM sales",
        "SELECT LOAD_FILE('/etc/passwd') FROM sales",
        "SELECT * INTO OUTFILE '/tmp/dump.csv' FROM sales",
        "SELECT FROM WHERE ???",
    ]

    for bad_sql in forbidden_queries:
        try:
            validate_and_sanitize_sql(bad_sql, approved_schema=_APPROVED_SCHEMA, max_rows=500)
            raise AssertionError(f"Expected SQLValidationError for query: {bad_sql!r}")
        except SQLValidationError:
            pass


def test_strip_sql_markdown_and_nl_to_sql_generation() -> None:
    """NL-to-SQL should strip markdown fences, validate via SQLGlot, and cache results."""
    clear_sql_cache()
    assert strip_sql_markdown("```sql\nSELECT 1\n```") == "SELECT 1"

    settings = Settings(
        _env_file=None,
        GEMINI_API_KEY="mock-key",
        GEMINI_MODEL="gemini-2.5-flash",
        QUERY_ROW_LIMIT=200,
    )
    tables = [
        {
            "table_name": "sales",
            "row_count": 50,
            "columns": [
                {"name": "product", "type": "VARCHAR(255)", "nullable": True},
                {"name": "revenue", "type": "FLOAT", "nullable": True},
            ],
        }
    ]
    fake_client = _FakeSQLClient(
        "```sql\nSELECT product, SUM(revenue) AS total_revenue FROM sales GROUP BY product ORDER BY total_revenue DESC\n```"
    )

    first = generate_and_validate_sql(
        question="Show me top products by revenue",
        tables=tables,
        settings=settings,
        client=fake_client,
    )
    second = generate_and_validate_sql(
        question="Show me top products by revenue",
        tables=tables,
        settings=settings,
        client=fake_client,
    )

    assert first["is_valid"] is True
    assert first["cached"] is False
    assert second["cached"] is True
    assert first["applied_limit"] == 200
    assert "LIMIT 200" in first["validated_sql"]
    assert len(fake_client.models.calls) == 1


def test_nl_to_sql_blocks_unsafe_gemini_output() -> None:
    """If Gemini emits destructive SQL, SQLGlot validation must reject it."""
    clear_sql_cache()
    settings = Settings(_env_file=None, GEMINI_API_KEY="mock-key")
    tables = [
        {
            "table_name": "sales",
            "row_count": 10,
            "columns": [{"name": "revenue", "type": "FLOAT", "nullable": True}],
        }
    ]
    unsafe_client = _FakeSQLClient("DROP TABLE sales;")

    try:
        generate_and_validate_sql(
            question="Delete everything",
            tables=tables,
            settings=settings,
            client=unsafe_client,
            use_cache=False,
        )
        raise AssertionError("Expected SQLValidationError when Gemini returns DROP TABLE")
    except SQLValidationError:
        pass


def test_phase5_api_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """FastAPI /sql/generate and /sql/validate should enforce schema and safety rules."""
    clear_sql_cache()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    monkeypatch.setenv("QUERY_ROW_LIMIT", "100")
    get_settings.cache_clear()

    db_file = tmp_path / "api_phase5.db"
    engine = create_engine(f"sqlite:///{db_file}", future=True)
    fake_client = _FakeSQLClient(
        "SELECT product, SUM(revenue) AS total_revenue FROM orders GROUP BY product"
    )
    app.dependency_overrides[get_optional_engine] = lambda: engine
    app.dependency_overrides[get_optional_gemini_client] = lambda: fake_client

    try:
        uploaded = save_uploaded_dataset(
            "orders.csv",
            b"product,revenue\nLaptop,1200\nMouse,25\n",
            data_dir=tmp_path,
        )
        store_dataset_in_database(
            uploaded["dataset_id"],
            version="original",
            table_name="orders",
            data_dir=tmp_path,
            engine=engine,
        )

        client = TestClient(app)

        gen_resp = client.post(
            "/api/v1/sql/generate",
            json={"question": "Which products have the highest sales?"},
        )
        assert gen_resp.status_code == 200
        gen_data = gen_resp.json()
        assert gen_data["is_valid"] is True
        assert gen_data["applied_limit"] == 100
        assert "LIMIT 100" in gen_data["validated_sql"]

        val_ok = client.post(
            "/api/v1/sql/validate",
            json={"sql": "SELECT product, revenue FROM orders LIMIT 5"},
        )
        assert val_ok.status_code == 200
        assert val_ok.json()["applied_limit"] == 5

        val_bad = client.post(
            "/api/v1/sql/validate",
            json={"sql": "DELETE FROM orders"},
        )
        assert val_bad.status_code == 400
    finally:
        clear_sql_cache()
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        engine.dispose()
