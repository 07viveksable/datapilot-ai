"""Tests for Phase 7: automated Plotly charts, structured Gemini insights, and analyze pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.agents.gemini_agent import (
    GeminiRateLimitError,
    GeminiServiceError,
    clear_response_cache,
    generate_business_insights,
)
from app.agents.sql_agent import clear_sql_cache
from app.api.routes import get_optional_engine, get_optional_gemini_client
from app.database.schema_manager import store_dataset_in_database
from app.main import app
from app.services.chart_service import ChartGenerationError, generate_chart
from app.services.file_service import save_uploaded_dataset
from app.services.query_service import clear_query_history
from app.utils.config import Settings, get_settings

_VALID_INSIGHTS_JSON = json.dumps(
    {
        "simple_explanation": "Laptop generated the highest revenue at $2,400, followed by Monitor at $900.",
        "observations": [
            "Laptop accounts for $2,400 across the returned results.",
            "Mouse is the lowest revenue item at $75.",
        ],
        "trends": ["Revenue is concentrated in high-ticket electronics."],
        "opportunities": ["Bundle accessories like Mouse with Laptop orders to increase order value."],
        "recommendations": ["Review stock availability for top-selling Laptop SKUs."],
        "assumptions_and_caveats": [
            "Observation only: higher price per unit does not prove higher profit margin without cost data.",
            "Correlation between product category and sales volume does not prove causation.",
        ],
    }
)


class _SequentialFakeModels:
    def __init__(self, responses: list[str], error: Exception | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._responses = list(responses)
        self._error = error

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._error is not None:
            raise self._error
        text = self._responses.pop(0) if self._responses else _VALID_INSIGHTS_JSON
        return SimpleNamespace(
            text=text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=60,
                candidates_token_count=30,
                total_tokens=90,
            ),
        )


class _SequentialFakeClient:
    def __init__(self, responses: list[str], error: Exception | None = None) -> None:
        self.models = _SequentialFakeModels(responses=responses, error=error)


def test_generate_chart_supports_all_six_visualizations() -> None:
    """Chart generator should auto-select and render KPI, bar, line, pie, scatter, and table."""
    # 1. KPI (single row numeric)
    kpi = generate_chart(
        rows=[{"total_revenue": 15250.5, "order_count": 42}],
        columns=["total_revenue", "order_count"],
        question="What is the total revenue?",
    )
    assert kpi["chart_type"] == "kpi"
    assert len(kpi["kpi_cards"]) == 2
    assert kpi["kpi_cards"][0]["formatted_value"] == "15,250.50"
    assert kpi["figure_json"]["data"][0]["type"] == "indicator"

    # 2. Bar (category + numeric)
    bar = generate_chart(
        rows=[{"product": "Laptop", "revenue": 2400}, {"product": "Mouse", "revenue": 75}],
        columns=["product", "revenue"],
        question="Show me top products",
    )
    assert bar["chart_type"] == "bar"
    assert bar["figure_json"]["data"][0]["type"] == "bar"

    # 3. Line (time series)
    line = generate_chart(
        rows=[
            {"order_month": "2026-01", "revenue": 1000},
            {"order_month": "2026-02", "revenue": 1450},
        ],
        columns=["order_month", "revenue"],
        question="Monthly revenue trend",
    )
    assert line["chart_type"] == "line"
    assert line["figure_json"]["data"][0]["mode"] == "lines+markers"

    # 4. Pie (share hint + non-negative values)
    pie = generate_chart(
        rows=[{"region": "North", "revenue": 600}, {"region": "South", "revenue": 400}],
        columns=["region", "revenue"],
        question="Revenue share by region",
    )
    assert pie["chart_type"] == "pie"
    assert pie["figure_json"]["data"][0]["type"] == "pie"

    # 5. Scatter (2 numeric columns)
    scatter = generate_chart(
        rows=[
            {"units": 2, "revenue": 200},
            {"units": 5, "revenue": 480},
            {"units": 8, "revenue": 790},
        ],
        columns=["units", "revenue"],
    )
    assert scatter["chart_type"] == "scatter"
    assert scatter["figure_json"]["data"][0]["mode"] == "markers"

    # 6. Table (empty rows -> no fake numbers!)
    empty_tbl = generate_chart(rows=[], columns=["product", "revenue"])
    assert empty_tbl["chart_type"] == "table"
    assert empty_tbl["row_count"] == 0
    assert empty_tbl["figure_json"]["data"][0]["type"] == "table"


def test_chart_fallbacks_and_invalid_column_rejection() -> None:
    """Negative pie values should fall back to bar, and bad columns must raise ChartGenerationError."""
    neg_pie = generate_chart(
        rows=[{"segment": "A", "profit": 200}, {"segment": "B", "profit": -50}],
        columns=["segment", "profit"],
        chart_type="pie",
    )
    assert neg_pie["chart_type"] == "bar"
    assert neg_pie["fallback_reason"] is not None

    try:
        generate_chart(
            rows=[{"product": "Laptop", "revenue": 100}],
            columns=["product", "revenue"],
            x_column="missing_col",
        )
        raise AssertionError("Expected ChartGenerationError for nonexistent column")
    except ChartGenerationError:
        pass


def test_generate_business_insights_caps_rows_caches_and_handles_empty() -> None:
    """Insights should skip API on empty rows, cap sample rows to 25, and cache repeats."""
    clear_response_cache()
    settings = Settings(_env_file=None, GEMINI_API_KEY="mock-key", GEMINI_MODEL="gemini-2.5-flash")

    # Empty rows must NOT call Gemini
    fake_client = _SequentialFakeClient([_VALID_INSIGHTS_JSON])
    empty_res = generate_business_insights(
        question="Which products have highest sales?",
        rows=[],
        columns=["product", "revenue"],
        settings=settings,
        client=fake_client,
    )
    assert empty_res["rows_analyzed"] == 0
    assert len(fake_client.models.calls) == 0

    # 40 rows -> capped at 25 sample rows for cost control, and cached on repeat
    many_rows = [{"product": f"Item_{i}", "revenue": i * 10} for i in range(1, 41)]
    first = generate_business_insights(
        question="Which products have highest sales?",
        rows=many_rows,
        columns=["product", "revenue"],
        settings=settings,
        client=fake_client,
    )
    second = generate_business_insights(
        question="Which products have highest sales?",
        rows=many_rows,
        columns=["product", "revenue"],
        settings=settings,
        client=fake_client,
    )

    assert first["rows_analyzed"] == 25
    assert first["total_rows"] == 40
    assert first["cached"] is False
    assert second["cached"] is True
    assert len(fake_client.models.calls) == 1
    assert "observations" in first["insights"]
    assert "assumptions_and_caveats" in first["insights"]


def test_insights_error_handling() -> None:
    """Invalid JSON and rate limits in insights generation must raise clear errors."""
    clear_response_cache()
    settings = Settings(_env_file=None, GEMINI_API_KEY="mock-key")
    rows = [{"product": "Laptop", "revenue": 1200}]

    try:
        generate_business_insights(
            question="Summary?",
            rows=rows,
            settings=settings,
            client=_SequentialFakeClient(["not-valid-json"]),
            use_cache=False,
        )
        raise AssertionError("Expected GeminiServiceError on malformed JSON")
    except GeminiServiceError:
        pass

    try:
        generate_business_insights(
            question="Summary?",
            rows=rows,
            settings=settings,
            client=_SequentialFakeClient([], error=RuntimeError("429 RESOURCE_EXHAUSTED")),
            use_cache=False,
        )
        raise AssertionError("Expected GeminiRateLimitError on 429")
    except GeminiRateLimitError:
        pass


def test_phase7_api_endpoints_and_full_analyze_flow(tmp_path: Path, monkeypatch) -> None:
    """End-to-end /analytics/analyze should execute SQL, build chart, and generate insights."""
    clear_response_cache()
    clear_sql_cache()
    clear_query_history()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    get_settings.cache_clear()

    engine = create_engine(f"sqlite:///{tmp_path / 'api_phase7.db'}", future=True)
    fake_client = _SequentialFakeClient(
        responses=[
            "SELECT product, SUM(revenue) AS total_revenue FROM sales GROUP BY product ORDER BY total_revenue DESC",
            _VALID_INSIGHTS_JSON,
        ]
    )
    app.dependency_overrides[get_optional_engine] = lambda: engine
    app.dependency_overrides[get_optional_gemini_client] = lambda: fake_client

    try:
        uploaded = save_uploaded_dataset(
            "sales.csv",
            b"product,revenue\nLaptop,2400\nMonitor,900\nMouse,75\n",
            data_dir=tmp_path,
        )
        store_dataset_in_database(
            uploaded["dataset_id"],
            version="original",
            table_name="sales",
            data_dir=tmp_path,
            engine=engine,
        )

        client = TestClient(app)

        # Standalone chart endpoint
        chart_resp = client.post(
            "/api/v1/charts/generate",
            json={
                "rows": [{"product": "Laptop", "revenue": 2400}, {"product": "Mouse", "revenue": 75}],
                "columns": ["product", "revenue"],
                "chart_type": "bar",
            },
        )
        assert chart_resp.status_code == 200
        assert chart_resp.json()["chart_type"] == "bar"

        # Standalone insights endpoint
        insights_resp = client.post(
            "/api/v1/insights/generate",
            json={
                "question": "Top products?",
                "rows": [],
                "columns": ["product", "revenue"],
            },
        )
        assert insights_resp.status_code == 200
        assert insights_resp.json()["rows_analyzed"] == 0

        # Full end-to-end analyze pipeline
        analyze_resp = client.post(
            "/api/v1/analytics/analyze",
            json={"question": "Which products have the highest sales?"},
        )
        assert analyze_resp.status_code == 200
        body = analyze_resp.json()
        assert body["row_count"] == 3
        assert body["rows"][0]["product"] == "Laptop"
        assert body["chart"]["chart_type"] == "bar"
        assert body["insights"]["insights"]["simple_explanation"].startswith("Laptop generated")
    finally:
        clear_response_cache()
        clear_sql_cache()
        clear_query_history()
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        engine.dispose()
