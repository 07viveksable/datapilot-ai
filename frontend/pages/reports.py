"""Reports page for DataPilot AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, DataPilotAPIClient
from frontend.ui_helpers import render_empty_state, render_page_header


def render(client: DataPilotAPIClient, theme_mode: str = "Dark Navy") -> None:
    """Render PDF & CSV report generation and download management."""
    del theme_mode
    render_page_header(
        "Reports & Exports",
        "Generate executive PDF reports with KPIs, charts, and business insights, or export query results to CSV.",
    )

    latest = st.session_state.get("latest_analysis") or st.session_state.get("sql_explorer_result")

    st.subheader("Generate New Report")
    if latest and latest.get("rows"):
        default_dataset = (
            st.session_state.get("active_table_name")
            or st.session_state.get("active_dataset_name")
            or "analytics_dataset"
        )
        default_question = latest.get("question") or "SQL Query Analysis"

        c1, c2 = st.columns(2)
        with c1:
            dataset_name = st.text_input("Dataset Name", value=default_dataset)
        with c2:
            report_title = st.text_input(
                "PDF Report Title",
                value="DataPilot AI - Business Analytics Report",
            )
        question_label = st.text_input("Business Summary Question", value=default_question)

        b_csv, b_pdf = st.columns(2)
        with b_csv:
            if st.button("Generate CSV Export", use_container_width=True):
                try:
                    meta = client.export_csv(
                        dataset_name=dataset_name.strip() or "dataset",
                        columns=latest["columns"],
                        rows=latest["rows"],
                    )
                    st.success(f"Generated CSV: `{meta['filename']}`")
                except APIClientError as exc:
                    st.error(str(exc))

        with b_pdf:
            if st.button("Generate PDF Report", type="primary", use_container_width=True):
                chart_info = latest.get("chart") or {}
                try:
                    with st.spinner("Rendering PDF report with KPIs and chart..."):
                        meta = client.generate_pdf(
                            {
                                "dataset_name": dataset_name.strip() or "dataset",
                                "report_title": report_title.strip() or "DataPilot AI Report",
                                "question": question_label.strip() or "Business Summary",
                                "validated_sql": latest.get("validated_sql"),
                                "columns": latest["columns"],
                                "rows": latest["rows"],
                                "column_summaries": latest.get("column_summaries", []),
                                "kpi_cards": chart_info.get("kpi_cards", []),
                                "chart": chart_info or None,
                                "insights": latest.get("insights"),
                            }
                        )
                    st.success(f"Generated PDF: `{meta['filename']}`")
                except APIClientError as exc:
                    st.error(str(exc))
    else:
        render_empty_state(
            "No query results ready for reporting yet",
            "Run an analysis on the AI Business Analyst or SQL Explorer page first, then return here to generate a PDF or CSV report.",
        )

    st.divider()
    st.subheader("Saved Reports")
    try:
        reports = client.list_reports().get("reports", [])
    except APIClientError as exc:
        st.error(str(exc))
        return

    if not reports:
        render_empty_state(
            "No saved reports yet",
            "Generated CSV and PDF files will appear here for download.",
        )
        return

    st.dataframe(
        pd.DataFrame(reports)[["filename", "format", "file_size_bytes", "modified_at"]],
        use_container_width=True,
        hide_index=True,
    )

    selected_file = st.selectbox("Select Report to Download", [r["filename"] for r in reports])
    selected_meta = next(r for r in reports if r["filename"] == selected_file)
    try:
        file_bytes = client.download_bytes(selected_meta["download_url"])
        mime = "application/pdf" if selected_meta["format"] == "pdf" else "text/csv"
        st.download_button(
            label=f"Download {selected_file}",
            data=file_bytes,
            file_name=selected_file,
            mime=mime,
            type="primary",
        )
    except APIClientError as exc:
        st.error(str(exc))
