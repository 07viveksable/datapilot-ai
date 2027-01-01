"""HTTP client connecting the Streamlit frontend to the DataPilot AI FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


class APIClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""


def get_default_api_url() -> str:
    """Return configured backend API base URL."""
    return os.getenv("DATAPILOT_API_URL", "http://127.0.0.1:8000/api/v1").rstrip("/")


class DataPilotAPIClient:
    """Thin, synchronous httpx client for all DataPilot AI backend endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 45.0) -> None:
        self.base_url = (base_url or get_default_api_url()).rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_body,
                    files=files,
                )
        except httpx.ConnectError as exc:
            raise APIClientError(
                f"Cannot reach FastAPI backend at {self.base_url}. "
                "Start it with: uvicorn app.main:app --reload"
            ) from exc
        except httpx.TimeoutException as exc:
            raise APIClientError("Request timed out while waiting for the backend.") from exc
        except httpx.HTTPError as exc:
            raise APIClientError(f"Network error communicating with backend: {exc}") from exc

        if resp.status_code >= 400:
            detail = self._extract_error_detail(resp)
            raise APIClientError(detail)

        return resp.json()

    @staticmethod
    def _extract_error_detail(resp: httpx.Response) -> str:
        try:
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("detail"):
                return str(payload["detail"])
        except Exception:
            pass
        return f"Backend returned HTTP {resp.status_code}."

    def download_bytes(self, download_url_or_path: str) -> bytes:
        """Download raw CSV/PDF bytes from a report download URL."""
        if download_url_or_path.startswith("http"):
            url = download_url_or_path
        elif download_url_or_path.startswith("/api/v1"):
            root = self.base_url.removesuffix("/api/v1")
            url = f"{root}{download_url_or_path}"
        else:
            url = f"{self.base_url}{download_url_or_path}"

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(url)
        except httpx.HTTPError as exc:
            raise APIClientError(f"Failed to download report: {exc}") from exc

        if resp.status_code >= 400:
            raise APIClientError(self._extract_error_detail(resp))
        return resp.content

    # System
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    # Datasets (Phase 2)
    def list_datasets(self) -> dict[str, Any]:
        return self._request("GET", "/datasets")

    def upload_dataset(self, filename: str, content: bytes, preview_rows: int = 15) -> dict[str, Any]:
        return self._request(
            "POST",
            "/datasets/upload",
            params={"preview_rows": preview_rows},
            files={"file": (filename, content)},
        )

    def preview_dataset(self, dataset_id: str, rows: int = 15, version: str = "original") -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/preview",
            params={"rows": rows, "version": version},
        )

    def profile_dataset(self, dataset_id: str, version: str = "original") -> dict[str, Any]:
        return self._request(
            "GET",
            f"/datasets/{dataset_id}/profile",
            params={"version": version},
        )

    def preview_cleaning(self, dataset_id: str, options: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/datasets/{dataset_id}/clean/preview", json_body=options)

    def apply_cleaning(self, dataset_id: str, options: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/datasets/{dataset_id}/clean/apply", json_body=options)

    # Database (Phase 3)
    def database_status(self, readonly: bool = False) -> dict[str, Any]:
        return self._request("GET", "/database/status", params={"readonly": readonly})

    def load_dataset_to_db(
        self,
        dataset_id: str,
        version: str = "cleaned",
        table_name: str | None = None,
        if_exists: str = "auto_rename",
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"version": version, "if_exists": if_exists}
        if table_name:
            body["table_name"] = table_name
        return self._request("POST", f"/database/datasets/{dataset_id}/load", json_body=body)

    def list_tables(self) -> dict[str, Any]:
        return self._request("GET", "/database/tables")

    def get_table_schema(self, table_name: str) -> dict[str, Any]:
        return self._request("GET", f"/database/tables/{table_name}/schema")

    # AI & SQL (Phases 4-7)
    def ai_status(self) -> dict[str, Any]:
        return self._request("GET", "/ai/status")

    def ask_schema_question(
        self,
        question: str,
        table_name: str | None = None,
        summary_context: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"question": question, "use_cache": use_cache}
        if table_name:
            body["table_name"] = table_name
        if summary_context:
            body["summary_context"] = summary_context
        return self._request("POST", "/ai/ask", json_body=body)

    def validate_sql(self, sql: str, table_name: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"sql": sql}
        if table_name:
            body["table_name"] = table_name
        return self._request("POST", "/sql/validate", json_body=body)

    def execute_sql(self, sql: str, table_name: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"sql": sql}
        if table_name:
            body["table_name"] = table_name
        return self._request("POST", "/query/execute", json_body=body)

    def query_history(self, limit: int = 25) -> dict[str, Any]:
        return self._request("GET", "/query/history", params={"limit": limit})

    def generate_chart(
        self,
        rows: list[dict[str, Any]],
        columns: list[str],
        chart_type: str = "auto",
        x_column: str | None = None,
        y_column: str | None = None,
        title: str | None = None,
        question: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "rows": rows,
            "columns": columns,
            "chart_type": chart_type,
        }
        if x_column:
            body["x_column"] = x_column
        if y_column:
            body["y_column"] = y_column
        if title:
            body["title"] = title
        if question:
            body["question"] = question
        return self._request("POST", "/charts/generate", json_body=body)

    def analyze_question(
        self,
        question: str,
        table_name: str | None = None,
        chart_type: str = "auto",
        include_insights: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "question": question,
            "chart_type": chart_type,
            "include_insights": include_insights,
            "use_cache": use_cache,
        }
        if table_name:
            body["table_name"] = table_name
        return self._request("POST", "/analytics/analyze", json_body=body)

    # Reports (Phase 8)
    def export_csv(
        self,
        dataset_name: str,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/reports/csv",
            json_body={"dataset_name": dataset_name, "columns": columns, "rows": rows},
        )

    def generate_pdf(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/reports/pdf", json_body=payload)

    def list_reports(self) -> dict[str, Any]:
        return self._request("GET", "/reports")
