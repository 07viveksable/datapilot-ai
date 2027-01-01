"""Phase 10 end-to-end integration tests and global error-handling verification."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.agents.gemini_agent import clear_response_cache
from app.agents.sql_agent import clear_sql_cache
from app.api.routes import get_optional_engine, get_optional_gemini_client
from app.main import create_app
from app.services.query_service import clear_query_history
from app.utils.config import get_settings


class _DemoModels:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        del model, contents, config
        text = self._responses.pop(0)
        return SimpleNamespace(
            text=text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=50,
                candidates_token_count=25,
                total_tokens=75,
            ),
        )


class _DemoClient:
    def __init__(self, responses: list[str]) -> None:
        self.models = _DemoModels(responses)


def test_full_end_to_end_pipeline_with_sample_dataset(tmp_path: Path, monkeypatch) -> None:
    """Complete workflow: upload sample CSV -> profile -> clean -> DB -> analyze -> PDF/CSV."""
    clear_response_cache()
    clear_sql_cache()
    clear_query_history()

    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key-for-e2e")
    get_settings.cache_clear()

    engine = create_engine(f"sqlite:///{tmp_path / 'e2e.db'}", future=True)
    insights_json = json.dumps(
        {
            "simple_explanation": "Laptop Pro and 4K Monitor generated the highest revenue.",
            "observations": ["Laptop Pro appears in 3 distinct cleaned orders."],
            "trends": ["Enterprise hardware items lead total sales."],
            "opportunities": ["Promote accessory bundles with Laptop Pro purchases."],
            "recommendations": ["Track inventory levels for Laptop Pro and 4K Monitor."],
            "assumptions_and_caveats": ["Observations reflect sample data only; correlation does not prove causation."],
        }
    )
    fake_client = _DemoClient(
        [
            "SELECT product, SUM(units_sold * unit_revenue) AS total_revenue FROM retail_sales GROUP BY product ORDER BY total_revenue DESC",
            insights_json,
        ]
    )

    test_app = create_app()
    test_app.dependency_overrides[get_optional_engine] = lambda: engine
    test_app.dependency_overrides[get_optional_gemini_client] = lambda: fake_client

    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "retail_sales_sample.csv"

    try:
        client = TestClient(test_app)

        # 0. Health reports Phase 10 complete
        health = client.get("/api/v1/health").json()
        assert health["phase"] == "Phase 10 - Complete"
        assert health["pending_modules"] == []

        # 1. Upload sample dataset
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("retail_sales_sample.csv", sample_path.read_bytes(), "text/csv")},
        )
        assert upload_resp.status_code == 201
        dataset_id = upload_resp.json()["dataset_id"]

        # 2. Profile original dataset
        profile_resp = client.get(f"/api/v1/datasets/{dataset_id}/profile")
        assert profile_resp.status_code == 200
        assert profile_resp.json()["summary"]["duplicate_rows"] == 1
        assert "Notes" in profile_resp.json()["issues"]["empty_columns"]

        # 3. Preview & apply cleaning
        clean_apply = client.post(f"/api/v1/datasets/{dataset_id}/clean/apply")
        assert clean_apply.status_code == 200
        assert clean_apply.json()["original_preserved"] is True

        # 4. Load cleaned dataset to DB
        load_resp = client.post(
            f"/api/v1/database/datasets/{dataset_id}/load",
            json={"version": "cleaned", "table_name": "retail_sales"},
        )
        assert load_resp.status_code == 201
        assert load_resp.json()["table_name"] == "retail_sales"
        assert load_resp.json()["rows_inserted"] == 10

        # 5. Full AI analysis pipeline
        analyze_resp = client.post(
            "/api/v1/analytics/analyze",
            json={"question": "Which products have the highest sales?", "table_name": "retail_sales"},
        )
        assert analyze_resp.status_code == 200
        analysis = analyze_resp.json()
        assert analysis["row_count"] == 5
        assert analysis["rows"][0]["product"] == "Laptop Pro"
        assert analysis["chart"]["chart_type"] == "bar"

        # 6. Export CSV & PDF report and download PDF
        csv_resp = client.post(
            "/api/v1/reports/csv",
            json={
                "dataset_name": "retail_sales",
                "columns": analysis["columns"],
                "rows": analysis["rows"],
            },
        )
        assert csv_resp.status_code == 201

        pdf_resp = client.post(
            "/api/v1/reports/pdf",
            json={
                "dataset_name": "retail_sales",
                "question": analysis["question"],
                "validated_sql": analysis["validated_sql"],
                "columns": analysis["columns"],
                "rows": analysis["rows"],
                "column_summaries": analysis["column_summaries"],
                "chart": analysis["chart"],
                "insights": analysis["insights"],
            },
        )
        assert pdf_resp.status_code == 201
        pdf_dl = client.get(pdf_resp.json()["download_url"])
        assert pdf_dl.status_code == 200
        assert pdf_dl.content.startswith(b"%PDF-")
    finally:
        clear_response_cache()
        clear_sql_cache()
        clear_query_history()
        get_settings.cache_clear()
        engine.dispose()


def test_global_exception_handler_hides_secrets(monkeypatch) -> None:
    """Unhandled exceptions must return HTTP 500 without leaking raw secrets."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaUltraSecretToken987")
    monkeypatch.setenv("DB_PASSWORD", "DbUltraSecretPass654")
    get_settings.cache_clear()

    test_app = create_app()

    @test_app.get("/_boom_test")
    def _boom() -> None:
        raise RuntimeError("Boom with AIzaUltraSecretToken987 and DbUltraSecretPass654")

    try:
        client = TestClient(test_app, raise_server_exceptions=False)
        resp = client.get("/_boom_test")
        assert resp.status_code == 500
        assert "AIzaUltraSecretToken987" not in resp.text
        assert "DbUltraSecretPass654" not in resp.text
        assert resp.json()["detail"] == "An unexpected internal error occurred. Check server logs for details."
    finally:
        get_settings.cache_clear()
