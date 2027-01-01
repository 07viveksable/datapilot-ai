"""Tests for Phase 6: safe read-only SQL execution, truncation, summaries, and history."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.agents.sql_agent import clear_sql_cache
from app.api.routes import get_optional_engine, get_optional_gemini_client
from app.database.schema_manager import list_tables_and_schemas, store_dataset_in_database
from app.main import app
from app.services.file_service import save_uploaded_dataset
from app.services.query_service import (
    ask_and_execute_query,
    clear_query_history,
    execute_validated_sql,
    get_query_history,
)
from app.utils.config import Settings, get_settings
from app.utils.security import SQLValidationError


class _FakeModels:
    def __init__(self, sql_text: str) -> None:
        self._sql_text = sql_text

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        return SimpleNamespace(
            text=self._sql_text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=40,
                candidates_token_count=15,
                total_tokens=55,
            ),
        )


class _FakeClient:
    def __init__(self, sql_text: str) -> None:
        self.models = _FakeModels(sql_text)


def test_execute_validated_sql_runs_aggregations_and_enforces_limit(tmp_path: Path) -> None:
    """Validated queries should return formatted rows, numeric summaries, and enforce row limits."""
    clear_query_history()
    engine = create_engine(f"sqlite:///{tmp_path / 'exec_test.db'}", future=True)

    try:
        rows_csv = "\n".join(
            ["product,revenue"]
            + [f"Product_{i % 3},{100 * (i + 1)}" for i in range(10)]
        ).encode("utf-8")
        uploaded = save_uploaded_dataset("sales.csv", rows_csv, data_dir=tmp_path)
        store_dataset_in_database(
            uploaded["dataset_id"],
            version="original",
            table_name="sales",
            data_dir=tmp_path,
            engine=engine,
        )
        tables = list_tables_and_schemas(engine=engine)
        settings = Settings(_env_file=None, QUERY_ROW_LIMIT=4)

        # Aggregation query
        agg = execute_validated_sql(
            sql="SELECT product, SUM(revenue) AS total_revenue FROM sales GROUP BY product ORDER BY total_revenue DESC",
            tables=tables,
            settings=settings,
            engine=engine,
        )
        assert agg["row_count"] == 3
        assert agg["truncated"] is False
        assert agg["columns"] == ["product", "total_revenue"]
        rev_summary = next(c for c in agg["column_summaries"] if c["name"] == "total_revenue")
        assert rev_summary["role"] == "numeric"
        assert rev_summary["sum"] == 5500.0

        # Detail query truncated at QUERY_ROW_LIMIT=4
        detail = execute_validated_sql(
            sql="SELECT product, revenue FROM sales",
            tables=tables,
            settings=settings,
            engine=engine,
        )
        assert detail["row_count"] == 4
        assert detail["applied_limit"] == 4
        assert detail["limit_enforced"] is True
        assert detail["at_row_limit"] is True

        # Unsafe query must be blocked before execution
        try:
            execute_validated_sql(
                sql="DROP TABLE sales",
                tables=tables,
                settings=settings,
                engine=engine,
            )
            raise AssertionError("Expected SQLValidationError for DROP TABLE")
        except SQLValidationError:
            pass
    finally:
        clear_query_history()
        engine.dispose()


def test_ask_and_execute_query_full_pipeline(tmp_path: Path) -> None:
    """NL-to-SQL + validation + read-only execution should return real DB results and log history."""
    clear_sql_cache()
    clear_query_history()
    engine = create_engine(f"sqlite:///{tmp_path / 'pipeline_test.db'}", future=True)

    try:
        csv_bytes = (
            b"customer,revenue\n"
            b"Acme,500\n"
            b"Beta,1200\n"
            b"Acme,300\n"
        )
        uploaded = save_uploaded_dataset("orders.csv", csv_bytes, data_dir=tmp_path)
        store_dataset_in_database(
            uploaded["dataset_id"],
            version="original",
            table_name="orders",
            data_dir=tmp_path,
            engine=engine,
        )
        tables = list_tables_and_schemas(engine=engine)
        settings = Settings(_env_file=None, GEMINI_API_KEY="mock-key", QUERY_ROW_LIMIT=50)
        fake_client = _FakeClient(
            "SELECT customer, SUM(revenue) AS total_revenue FROM orders GROUP BY customer ORDER BY total_revenue DESC"
        )

        result = ask_and_execute_query(
            question="Which customers have the highest revenue?",
            tables=tables,
            settings=settings,
            engine=engine,
            client=fake_client,
        )

        assert result["row_count"] == 2
        assert result["rows"][0]["customer"] == "Beta"
        assert result["rows"][0]["total_revenue"] == 1200
        assert result["rows"][1]["customer"] == "Acme"
        assert result["rows"][1]["total_revenue"] == 800
        assert "LIMIT 50" in result["validated_sql"]

        history = get_query_history()
        assert len(history) == 1
        assert history[0]["question"] == "Which customers have the highest revenue?"
    finally:
        clear_sql_cache()
        clear_query_history()
        engine.dispose()


def test_phase6_api_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """FastAPI Phase 6 endpoints should execute validated SQL, block bad SQL, and expose history."""
    clear_sql_cache()
    clear_query_history()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    monkeypatch.setenv("QUERY_ROW_LIMIT", "100")
    get_settings.cache_clear()

    engine = create_engine(f"sqlite:///{tmp_path / 'api_phase6.db'}", future=True)
    fake_client = _FakeClient("SELECT SUM(revenue) AS total_revenue FROM orders")
    app.dependency_overrides[get_optional_engine] = lambda: engine
    app.dependency_overrides[get_optional_gemini_client] = lambda: fake_client

    try:
        uploaded = save_uploaded_dataset(
            "orders.csv",
            b"product,revenue\nLaptop,1200\nMouse,50\n",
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

        exec_resp = client.post(
            "/api/v1/query/execute",
            json={"sql": "SELECT product, revenue FROM orders ORDER BY revenue DESC"},
        )
        assert exec_resp.status_code == 200
        assert exec_resp.json()["row_count"] == 2
        assert exec_resp.json()["rows"][0]["product"] == "Laptop"

        bad_exec_resp = client.post(
            "/api/v1/query/execute",
            json={"sql": "DELETE FROM orders"},
        )
        assert bad_exec_resp.status_code == 400

        ask_resp = client.post(
            "/api/v1/query/ask",
            json={"question": "What is the total revenue?"},
        )
        assert ask_resp.status_code == 200
        assert ask_resp.json()["rows"][0]["total_revenue"] == 1250

        hist_resp = client.get("/api/v1/query/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json()["count"] == 2
    finally:
        clear_sql_cache()
        clear_query_history()
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        engine.dispose()
