"""Tests for Phase 4: Gemini API integration, schema context, caching, and error handling.

Uses mock Gemini clients so tests consume zero API quota.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.agents.gemini_agent import (
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiServiceError,
    ask_business_analyst,
    check_gemini_status,
    clear_response_cache,
    create_gemini_client,
    format_schema_context,
)
from app.api.routes import get_optional_engine, get_optional_gemini_client
from app.database.schema_manager import store_dataset_in_database
from app.main import app
from app.services.file_service import save_uploaded_dataset
from app.utils.config import Settings, get_settings


class _FakeModels:
    """Mock `client.models` recording calls and returning stubbed responses or errors."""

    def __init__(self, response_text: str = "Mock analyst insight.", error: Exception | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._response_text = response_text
        self._error = error

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._error is not None:
            raise self._error
        return SimpleNamespace(
            text=self._response_text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=42,
                candidates_token_count=18,
                total_token_count=60,
            ),
        )


class _FakeGeminiClient:
    """Minimal stand-in for `google.genai.Client`."""

    def __init__(self, response_text: str = "Mock analyst insight.", error: Exception | None = None) -> None:
        self.models = _FakeModels(response_text=response_text, error=error)


def test_gemini_status_and_missing_key_rejection() -> None:
    """Missing or placeholder keys must report unconfigured and fail cleanly."""
    clear_response_cache()
    unconfigured = Settings(_env_file=None, GEMINI_API_KEY="your_gemini_api_key_here")
    status_info = check_gemini_status(unconfigured)
    assert status_info["configured"] is False
    assert status_info["free_tier_mode"] is True

    try:
        create_gemini_client(unconfigured)
        raise AssertionError("Expected GeminiConfigurationError for placeholder API key")
    except GeminiConfigurationError:
        pass


def test_format_schema_context_contains_schema_not_raw_rows() -> None:
    """Schema formatter should include table/column metadata and summarized context only."""
    tables = [
        {
            "table_name": "orders",
            "row_count": 1200,
            "columns": [
                {"name": "order_id", "type": "BIGINT", "nullable": False},
                {"name": "revenue", "type": "FLOAT", "nullable": True},
            ],
        }
    ]
    text = format_schema_context(tables, summary_context="Total rows: 1200, missing: 0")
    assert "Table `orders` (1200 rows):" in text
    assert "revenue: FLOAT (NULL)" in text
    assert "Additional Summarized Context:" in text


def test_ask_business_analyst_uses_configured_model_and_cache() -> None:
    """Identical questions should hit cache on repeat to conserve free-tier quota."""
    clear_response_cache()
    settings = Settings(
        _env_file=None,
        GEMINI_API_KEY="fake-key-for-mock",
        GEMINI_MODEL="gemini-2.5-flash",
    )
    fake_client = _FakeGeminiClient(
        response_text="To compute total revenue, sum the `revenue` column in `orders`."
    )
    tables = [
        {
            "table_name": "orders",
            "row_count": 500,
            "columns": [{"name": "revenue", "type": "FLOAT", "nullable": True}],
        }
    ]

    first = ask_business_analyst(
        question="What is the total revenue?",
        tables=tables,
        settings=settings,
        client=fake_client,
    )
    second = ask_business_analyst(
        question="  what is the total revenue? ",
        tables=tables,
        settings=settings,
        client=fake_client,
    )

    assert first["cached"] is False
    assert second["cached"] is True
    assert first["model"] == "gemini-2.5-flash"
    assert first["schema_tables_used"] == ["orders"]
    assert first["usage"] == {"prompt_tokens": 42, "output_tokens": 18, "total_tokens": 60}
    assert len(fake_client.models.calls) == 1
    assert "Table `orders`" in str(fake_client.models.calls[0]["contents"])


def test_gemini_error_handling_and_secret_redaction() -> None:
    """Rate limits, auth failures, empty responses, and secret leaks must be handled safely."""
    clear_response_cache()
    settings = Settings(
        _env_file=None,
        GEMINI_API_KEY="AIzaSuperSecretKey999",
        GEMINI_MODEL="gemini-2.5-flash",
    )

    # Rate limit -> GeminiRateLimitError
    rate_err = RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for free tier")
    try:
        ask_business_analyst(
            "Top 10 products?",
            settings=settings,
            client=_FakeGeminiClient(error=rate_err),
            use_cache=False,
        )
        raise AssertionError("Expected GeminiRateLimitError")
    except GeminiRateLimitError as exc:
        assert "rate limit" in str(exc).lower()

    # Invalid API key -> GeminiConfigurationError without leaking key
    auth_err = RuntimeError("401 API_KEY_INVALID for key AIzaSuperSecretKey999")
    try:
        ask_business_analyst(
            "Top 10 products?",
            settings=settings,
            client=_FakeGeminiClient(error=auth_err),
            use_cache=False,
        )
        raise AssertionError("Expected GeminiConfigurationError")
    except GeminiConfigurationError as exc:
        assert "AIzaSuperSecretKey999" not in str(exc)

    # Empty response -> GeminiServiceError
    try:
        ask_business_analyst(
            "Top 10 products?",
            settings=settings,
            client=_FakeGeminiClient(response_text="   "),
            use_cache=False,
        )
        raise AssertionError("Expected GeminiServiceError for empty response")
    except GeminiServiceError:
        pass


def test_phase4_api_endpoints_with_mocked_gemini(tmp_path: Path, monkeypatch) -> None:
    """FastAPI Phase 4 endpoints should inspect DB schemas and handle AI responses/errors."""
    clear_response_cache()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "mock-valid-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    get_settings.cache_clear()

    db_file = tmp_path / "api_phase4.db"
    engine = create_engine(f"sqlite:///{db_file}", future=True)
    fake_client = _FakeGeminiClient(response_text="Use `sales_data.revenue` and `sales_data.product`.")

    app.dependency_overrides[get_optional_engine] = lambda: engine
    app.dependency_overrides[get_optional_gemini_client] = lambda: fake_client

    try:
        uploaded = save_uploaded_dataset(
            "sales_data.csv",
            b"product,revenue\nLaptop,1200\nMouse,25\n",
            data_dir=tmp_path,
        )
        store_dataset_in_database(
            uploaded["dataset_id"],
            version="original",
            table_name="sales_data",
            data_dir=tmp_path,
            engine=engine,
        )

        client = TestClient(app)

        status_resp = client.get("/api/v1/ai/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["configured"] is True

        ask_resp = client.post(
            "/api/v1/ai/ask",
            json={"question": "Which products have the highest sales?"},
        )
        assert ask_resp.status_code == 200
        body = ask_resp.json()
        assert body["schema_tables_used"] == ["sales_data"]
        assert "sales_data.revenue" in body["answer"]

        missing_tbl_resp = client.post(
            "/api/v1/ai/ask",
            json={"question": "Total sales?", "table_name": "nonexistent_tbl"},
        )
        assert missing_tbl_resp.status_code == 404

        # Rate-limit error maps to HTTP 429
        app.dependency_overrides[get_optional_gemini_client] = lambda: _FakeGeminiClient(
            error=RuntimeError("429 RESOURCE_EXHAUSTED")
        )
        rate_resp = client.post(
            "/api/v1/ai/ask",
            json={"question": "Any major trends?", "use_cache": False},
        )
        assert rate_resp.status_code == 429
    finally:
        clear_response_cache()
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        engine.dispose()
