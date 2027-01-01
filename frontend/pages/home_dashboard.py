"""Home Dashboard page for DataPilot AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, DataPilotAPIClient
from frontend.ui_helpers import render_empty_state, render_kpi_row, render_page_header


def render(client: DataPilotAPIClient, theme_mode: str = "Dark Navy") -> None:
    """Render the Home Dashboard overview."""
    del theme_mode
    render_page_header(
        "DataPilot AI - Executive Workspace",
        "Upload business datasets, automate cleaning, store in MySQL, and ask AI-powered analytics questions.",
    )

    try:
        with st.spinner("Loading workspace status..."):
            health = client.health()
            datasets_resp = client.list_datasets()
            reports_resp = client.list_reports()
            history_resp = client.query_history(limit=10)
    except APIClientError as exc:
        st.error(str(exc))
        return

    try:
        tables_resp = client.list_tables()
        table_count = tables_resp.get("table_count", 0)
        tables = tables_resp.get("tables", [])
        db_ok = True
    except APIClientError:
        table_count = 0
        tables = []
        db_ok = False

    cfg = health.get("config", {})
    dataset_count = datasets_resp.get("count", 0)
    report_count = reports_resp.get("count", 0)

    render_kpi_row(
        [
            {"label": "Uploaded Datasets", "formatted_value": f"{dataset_count:,}"},
            {"label": "MySQL Tables", "formatted_value": f"{table_count:,}" if db_ok else "Offline"},
            {"label": "Saved Reports", "formatted_value": f"{report_count:,}"},
            {
                "label": "Gemini Model",
                "formatted_value": str(cfg.get("gemini_model", "Not set")),
            },
        ]
    )

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("System Readiness")
        gemini_ready = bool(cfg.get("gemini_configured"))
        st.markdown(
            f"- **API Status:** Online (`{health.get('version', '0.1.0')}`)\n"
            f"- **Gemini AI:** {'Configured (Free-tier Flash ready)' if gemini_ready else 'API key not set in .env'}\n"
            f"- **MySQL Database:** {'Connected' if db_ok else 'Not connected yet (check .env or MySQL service)'}\n"
            f"- **Row Guardrail:** Max `{cfg.get('query_row_limit', 500)}` rows per query"
        )

        st.subheader("Quick Workflow")
        st.markdown(
            "1. **Data Upload** — Upload a CSV or Excel (`.xlsx`) dataset.\n"
            "2. **Data Quality** — Inspect issues, preview fixes, and save a cleaned copy.\n"
            "3. **Database Explorer** — Store the cleaned table in MySQL.\n"
            "4. **AI Business Analyst** — Ask English questions to get SQL, charts, and insights.\n"
            "5. **Reports** — Export query results to CSV or download a full PDF report."
        )

    with col_right:
        st.subheader("Recent Query History")
        history = history_resp.get("history", [])
        if history:
            hist_df = pd.DataFrame(history)[
                ["timestamp", "question", "row_count", "execution_time_ms"]
            ]
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
        else:
            render_empty_state(
                "No queries executed yet",
                "Run a question in AI Business Analyst or SQL Explorer to see recent activity here.",
            )

    if tables:
        st.subheader("Active Database Tables")
        summary_rows = [
            {
                "Table Name": t["table_name"],
                "Rows": t["row_count"],
                "Columns": t["column_count"],
            }
            for t in tables
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
