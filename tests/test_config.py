"""Tests for Phase 1 configuration, secret protection, and FastAPI health check."""

import json

from fastapi.testclient import TestClient

from app.main import app
from app.utils.config import Settings, get_settings
from app.utils.security import redact_secrets


def test_default_settings_load_without_secrets(monkeypatch) -> None:
    """Settings should load safely with defaults and report unconfigured Gemini."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DB_PASSWORD", raising=False)

    settings = Settings(_env_file=None)
    assert settings.APP_NAME == "DataPilot AI"
    assert settings.GEMINI_MODEL == "gemini-2.5-flash"
    assert settings.DB_PORT == 3306
    assert settings.is_gemini_configured() is False
    assert settings.is_database_configured() is True


def test_placeholder_gemini_key_treated_as_unconfigured() -> None:
    """Placeholder values from .env.example must not count as configured."""
    settings = Settings(_env_file=None, GEMINI_API_KEY="your_gemini_api_key_here")
    assert settings.is_gemini_configured() is False


def test_env_overrides_and_secret_masking(monkeypatch) -> None:
    """Configured secrets must work internally without appearing in safe_summary."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-api-key-123")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("DB_PASSWORD", "super-secret-db-pass")
    monkeypatch.setenv("QUERY_ROW_LIMIT", "250")

    get_settings.cache_clear()
    try:
        settings = Settings(_env_file=None)
        assert settings.is_gemini_configured() is True
        assert settings.GEMINI_MODEL == "gemini-2.5-flash-lite"
        assert settings.QUERY_ROW_LIMIT == 250

        summary_text = json.dumps(settings.safe_summary())
        assert "test-secret-api-key-123" not in summary_text
        assert "super-secret-db-pass" not in summary_text
    finally:
        get_settings.cache_clear()


def test_redact_secrets_removes_sensitive_values() -> None:
    """Secret redaction should replace known secret strings in log messages."""
    raw = "Connection failed for password=my_db_secret using key=AIzaFakeKey"
    cleaned = redact_secrets(raw, secrets=["my_db_secret", "AIzaFakeKey"])
    assert "my_db_secret" not in cleaned
    assert "AIzaFakeKey" not in cleaned
    assert cleaned.count("[REDACTED]") == 2


def test_health_endpoint_does_not_expose_secrets(monkeypatch) -> None:
    """Health endpoint should return 200 OK and never expose configured secrets."""
    monkeypatch.setenv("GEMINI_API_KEY", "top-secret-gemini-key")
    monkeypatch.setenv("DB_PASSWORD", "top-secret-mysql-pass")
    get_settings.cache_clear()

    try:
        client = TestClient(app)
        response = client.get("/api/v1/health")

        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["config"]["gemini_configured"] is True
        assert "top-secret-gemini-key" not in response.text
        assert "top-secret-mysql-pass" not in response.text
    finally:
        get_settings.cache_clear()
