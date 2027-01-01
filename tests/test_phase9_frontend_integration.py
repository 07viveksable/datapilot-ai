"""Tests for Phase 9: dataset listing endpoint, API client, and Streamlit 8-page UI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.main import app
from app.services.file_service import save_uploaded_dataset
from app.utils.config import get_settings
from frontend.api_client import APIClientError, DataPilotAPIClient
from frontend.streamlit_app import PAGES


def test_list_datasets_endpoint(tmp_path: Path, monkeypatch) -> None:
    """GET /api/v1/datasets should list uploaded datasets for the Streamlit UI."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()

    try:
        save_uploaded_dataset("first.csv", b"a,b\n1,2\n", data_dir=tmp_path)
        save_uploaded_dataset("second.csv", b"x,y\n3,4\n", data_dir=tmp_path)

        client = TestClient(app)
        resp = client.get("/api/v1/datasets")
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 2
        names = {d["original_filename"] for d in body["datasets"]}
        assert names == {"first.csv", "second.csv"}
    finally:
        get_settings.cache_clear()


def test_all_eight_pages_registered_and_callable() -> None:
    """All 8 required SaaS pages must be registered in Streamlit navigation."""
    expected_pages = [
        "Home Dashboard",
        "Data Upload",
        "Data Quality",
        "Database Explorer",
        "AI Business Analyst",
        "SQL Explorer",
        "Analytics Dashboard",
        "Reports",
    ]
    assert list(PAGES.keys()) == expected_pages
    for render_fn in PAGES.values():
        assert callable(render_fn)


def test_api_client_error_handling_and_request_formatting() -> None:
    """DataPilotAPIClient should handle offline backends and HTTP error payloads cleanly."""
    def _error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok", "version": "0.1.0", "config": {}})
        return httpx.Response(400, json={"detail": "Validation failed cleanly."})

    transport = httpx.MockTransport(_error_handler)
    with patch("frontend.api_client.httpx.Client", return_value=httpx.Client(transport=transport)):
        api = DataPilotAPIClient(base_url="http://mockserver/api/v1")
        health = api.health()
        assert health["status"] == "ok"

    with patch("frontend.api_client.httpx.Client", return_value=httpx.Client(transport=transport)):
        api = DataPilotAPIClient(base_url="http://mockserver/api/v1")
        try:
            api.validate_sql("DROP TABLE x")
            raise AssertionError("Expected APIClientError on HTTP 400")
        except APIClientError as exc:
            assert "Validation failed cleanly." in str(exc)


def test_streamlit_app_smoke_render_handles_offline_backend() -> None:
    """Streamlit app should render cleanly even if FastAPI backend is offline."""
    with patch.object(
        DataPilotAPIClient,
        "_request",
        side_effect=APIClientError("Cannot reach FastAPI backend at http://127.0.0.1:8000/api/v1."),
    ):
        app_path = Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py"
        at = AppTest.from_file(app_path, default_timeout=15)
        at.run()
        assert not at.exception
        assert len(at.sidebar.radio) == 2
