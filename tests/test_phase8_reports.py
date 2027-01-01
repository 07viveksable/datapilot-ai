"""Tests for Phase 8: CSV export, PDF report generation, chart embedding, and downloads."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services.report_service import (
    GeneratePDFReportRequest,
    ReportGenerationError,
    ReportNotFoundError,
    export_results_to_csv,
    generate_pdf_report,
    get_report_file_path,
    list_generated_reports,
)
from app.utils.config import get_settings


def test_export_results_to_csv_and_reject_empty(tmp_path: Path) -> None:
    """CSV export should write valid CSV content and reject completely empty payloads."""
    res = export_results_to_csv(
        dataset_name="sales_2026.csv",
        columns=["product", "revenue"],
        rows=[{"product": "Laptop", "revenue": 2400}, {"product": "Mouse", "revenue": 75}],
        reports_dir=tmp_path,
    )
    assert res["format"] == "csv"
    assert res["row_count"] == 2
    saved = tmp_path / res["filename"]
    assert saved.exists()
    text = saved.read_text(encoding="utf-8-sig")
    assert "product,revenue" in text
    assert "Laptop,2400" in text

    try:
        export_results_to_csv(dataset_name="empty", rows=[], columns=[], reports_dir=tmp_path)
        raise AssertionError("Expected ReportGenerationError for empty CSV export")
    except ReportGenerationError:
        pass


def test_generate_pdf_report_with_kpis_chart_and_insights(tmp_path: Path) -> None:
    """PDF generator should embed KPIs, rendered chart PNG, insights, SQL, and table preview."""
    payload = GeneratePDFReportRequest(
        dataset_name="retail_sales_q1.csv",
        question="Which products generate the highest revenue?",
        validated_sql="SELECT product, SUM(revenue) AS total_revenue FROM retail_sales_q1 GROUP BY product LIMIT 500",
        columns=["product", "total_revenue"],
        rows=[
            {"product": "Laptop", "total_revenue": 2400.0},
            {"product": "Monitor", "total_revenue": 900.0},
            {"product": "Mouse", "total_revenue": 75.0},
        ],
        column_summaries=[
            {"name": "total_revenue", "role": "numeric", "sum": 3375.0, "avg": 1125.0}
        ],
        insights={
            "simple_explanation": "Laptop leads revenue at ₹2,400 — outperforming Monitor and Mouse.",
            "observations": ["Laptop represents the largest single product revenue line."],
            "trends": ["High-ticket items drive most revenue."],
            "opportunities": ["• Bundle accessories with laptops."],
            "recommendations": ["Prioritize Laptop inventory."],
            "assumptions_and_caveats": ["Correlation does not prove causation."],
        },
    )

    res = generate_pdf_report(payload, reports_dir=tmp_path)
    assert res["format"] == "pdf"
    assert res["dataset_name"] == "retail_sales_q1.csv"
    assert res["has_chart"] is True
    assert res["kpi_count"] >= 2

    pdf_path = tmp_path / res["filename"]
    assert pdf_path.exists()
    raw_bytes = pdf_path.read_bytes()
    assert raw_bytes.startswith(b"%PDF-")
    assert len(raw_bytes) > 1500


def test_generate_pdf_supports_pie_and_line_charts(tmp_path: Path) -> None:
    """PDF chart renderer should support pie and line charts cleanly."""
    pie_res = generate_pdf_report(
        GeneratePDFReportRequest(
            dataset_name="regional_share",
            question="Revenue share by region",
            columns=["region", "revenue"],
            rows=[{"region": "North", "revenue": 600}, {"region": "South", "revenue": 400}],
        ),
        reports_dir=tmp_path,
    )
    assert pie_res["has_chart"] is True

    line_res = generate_pdf_report(
        GeneratePDFReportRequest(
            dataset_name="monthly_trend",
            question="Monthly trend",
            columns=["order_month", "revenue"],
            rows=[{"order_month": "2026-01", "revenue": 100}, {"order_month": "2026-02", "revenue": 250}],
        ),
        reports_dir=tmp_path,
    )
    assert line_res["has_chart"] is True


def test_list_reports_and_path_traversal_protection(tmp_path: Path) -> None:
    """Report listing and download lookup must prevent directory traversal."""
    export_results_to_csv("orders.csv", rows=[{"a": 1}], columns=["a"], reports_dir=tmp_path)
    reports = list_generated_reports(reports_dir=tmp_path)
    assert len(reports) == 1

    valid_path = get_report_file_path(reports[0]["filename"], reports_dir=tmp_path)
    assert valid_path.exists()

    for unsafe in ["../.env", "..\\secrets.txt", "nonexistent.pdf", "bad.exe"]:
        try:
            get_report_file_path(unsafe, reports_dir=tmp_path)
            raise AssertionError(f"Expected ReportNotFoundError for {unsafe!r}")
        except ReportNotFoundError:
            pass


def test_phase8_api_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """FastAPI Phase 8 endpoints should generate, list, and serve CSV and PDF reports."""
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    get_settings.cache_clear()

    try:
        client = TestClient(app)

        csv_resp = client.post(
            "/api/v1/reports/csv",
            json={
                "dataset_name": "sales_data",
                "columns": ["product", "revenue"],
                "rows": [{"product": "Laptop", "revenue": 2400}],
            },
        )
        assert csv_resp.status_code == 201
        csv_dl = client.get(csv_resp.json()["download_url"])
        assert csv_dl.status_code == 200
        assert "Laptop,2400" in csv_dl.text

        pdf_resp = client.post(
            "/api/v1/reports/pdf",
            json={
                "dataset_name": "sales_data",
                "question": "Top products?",
                "columns": ["product", "revenue"],
                "rows": [{"product": "Laptop", "revenue": 2400}, {"product": "Mouse", "revenue": 75}],
            },
        )
        assert pdf_resp.status_code == 201
        pdf_dl = client.get(pdf_resp.json()["download_url"])
        assert pdf_dl.status_code == 200
        assert pdf_dl.headers["content-type"].startswith("application/pdf")
        assert pdf_dl.content.startswith(b"%PDF-")

        list_resp = client.get("/api/v1/reports")
        assert list_resp.status_code == 200
        assert list_resp.json()["count"] == 2

        missing_resp = client.get("/api/v1/reports/does_not_exist.pdf/download")
        assert missing_resp.status_code == 404
    finally:
        get_settings.cache_clear()
