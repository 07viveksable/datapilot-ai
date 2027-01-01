"""AI Business Analyst page for DataPilot AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, DataPilotAPIClient
from frontend.ui_helpers import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_plotly_figure,
)

_SAMPLE_QUESTIONS = [
    "What is the total revenue?",
    "Which products have the highest sales?",
    "What is the average order value?",
    "Which month has the highest revenue?",
    "Which customers place the most orders?",
    "What are the major business trends?",
    "Show me the top 10 products.",
]


def _render_insights_block(insights_wrapper: dict | None) -> None:
    if not insights_wrapper:
        return
    insights = insights_wrapper.get("insights", insights_wrapper)
    st.markdown(f"**Summary:** {insights.get('simple_explanation', '')}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Key Observations**")
        for item in insights.get("observations", []):
            st.markdown(f"- {item}")

        st.markdown("**Trends**")
        for item in insights.get("trends", []):
            st.markdown(f"- {item}")

    with col2:
        st.markdown("**Opportunities**")
        for item in insights.get("opportunities", []):
            st.markdown(f"- {item}")

        st.markdown("**Recommendations**")
        for item in insights.get("recommendations", []):
            st.markdown(f"- {item}")

    caveats = insights.get("assumptions_and_caveats", [])
    if caveats:
        with st.expander("Assumptions & Caveats"):
            for item in caveats:
                st.markdown(f"- {item}")


def render(client: DataPilotAPIClient, theme_mode: str = "Dark Navy") -> None:
    """Render natural-language analytics, SQL display, charts, insights, and chat history."""
    render_page_header(
        "AI Business Analyst",
        "Ask business questions in plain English. DataPilot AI generates & validates SQL, executes read-only, plots charts, and explains results.",
    )

    try:
        tables = client.list_tables().get("tables", [])
    except APIClientError as exc:
        st.error(str(exc))
        return

    if not tables:
        render_empty_state(
            "No tables loaded in MySQL yet",
            "Upload a dataset, clean it, and load it into MySQL on the Database Explorer page first.",
        )
        return

    table_names = ["All Approved Tables"] + [t["table_name"] for t in tables]
    active_tbl = st.session_state.get("active_table_name")
    default_idx = table_names.index(active_tbl) if active_tbl in table_names else 0

    col_tbl, col_chart, col_ins = st.columns([1.4, 1, 1])
    with col_tbl:
        selected_tbl = st.selectbox("Target Table Scope", table_names, index=default_idx)
    with col_chart:
        chart_type = st.selectbox(
            "Chart Mode",
            ["auto", "bar", "line", "pie", "scatter", "kpi", "table"],
            index=0,
        )
    with col_ins:
        include_insights = st.checkbox("Generate AI Insights", value=True)

    target_table = None if selected_tbl == "All Approved Tables" else selected_tbl

    st.markdown("**Sample Questions**")
    sample_cols = st.columns(4)
    for idx, sample_q in enumerate(_SAMPLE_QUESTIONS):
        with sample_cols[idx % 4]:
            if st.button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["analyst_question_input"] = sample_q

    question = st.text_area(
        "Ask a business question",
        key="analyst_question_input",
        placeholder="e.g., Which products have the highest sales?",
        height=80,
    )

    if st.button("Analyze Question", type="primary"):
        if not question.strip():
            st.warning("Please enter a business question first.")
        else:
            try:
                with st.spinner("Generating SQL, validating with SQLGlot, executing query, and building insights..."):
                    analysis = client.analyze_question(
                        question=question.strip(),
                        table_name=target_table,
                        chart_type=chart_type,
                        include_insights=include_insights,
                    )
                st.session_state["latest_analysis"] = analysis
                history = st.session_state.setdefault("analyst_chat_history", [])
                history.insert(0, analysis)
                st.session_state["analyst_chat_history"] = history[:20]
            except APIClientError as exc:
                st.error(str(exc))

    latest = st.session_state.get("latest_analysis")
    if latest:
        st.divider()
        st.subheader(f"Results for: {latest['question']}")

        with st.expander("Generated & Validated SQL (Read-Only)", expanded=True):
            st.code(latest["validated_sql"], language="sql")
            st.caption(
                f"Model: `{latest.get('model')}` | Rows: `{latest['row_count']}` | "
                f"Time: `{latest['execution_time_ms']} ms` | "
                f"Read-Only User: `{latest.get('using_readonly_account')}`"
            )

        chart_info = latest.get("chart") or {}
        if chart_info.get("kpi_cards"):
            render_kpi_row(chart_info["kpi_cards"])

        if chart_info.get("figure_json"):
            render_plotly_figure(chart_info["figure_json"], theme_mode=theme_mode)
            if chart_info.get("fallback_reason"):
                st.caption(chart_info["fallback_reason"])

        if latest.get("insights"):
            st.subheader("Business Insights")
            _render_insights_block(latest["insights"])

        if latest.get("rows"):
            st.subheader("Query Result Table")
            st.dataframe(pd.DataFrame(latest["rows"]), use_container_width=True)

            dl1, dl2 = st.columns(2)
            dataset_label = target_table or st.session_state.get("active_dataset_name") or "analytics_query"
            with dl1:
                if st.button("Export Results to CSV", use_container_width=True):
                    try:
                        csv_meta = client.export_csv(
                            dataset_name=dataset_label,
                            columns=latest["columns"],
                            rows=latest["rows"],
                        )
                        csv_bytes = client.download_bytes(csv_meta["download_url"])
                        st.download_button(
                            "Download CSV File",
                            data=csv_bytes,
                            file_name=csv_meta["filename"],
                            mime="text/csv",
                            use_container_width=True,
                        )
                    except APIClientError as exc:
                        st.error(str(exc))

            with dl2:
                if st.button("Build PDF Report", use_container_width=True):
                    try:
                        with st.spinner("Creating PDF report..."):
                            pdf_meta = client.generate_pdf(
                                {
                                    "dataset_name": dataset_label,
                                    "question": latest["question"],
                                    "validated_sql": latest["validated_sql"],
                                    "columns": latest["columns"],
                                    "rows": latest["rows"],
                                    "column_summaries": latest.get("column_summaries", []),
                                    "kpi_cards": chart_info.get("kpi_cards", []),
                                    "chart": chart_info,
                                    "insights": latest.get("insights"),
                                }
                            )
                        pdf_bytes = client.download_bytes(pdf_meta["download_url"])
                        st.download_button(
                            "Download PDF Report",
                            data=pdf_bytes,
                            file_name=pdf_meta["filename"],
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    except APIClientError as exc:
                        st.error(str(exc))

    chat_history = st.session_state.get("analyst_chat_history", [])
    if len(chat_history) > 1:
        st.divider()
        st.subheader("Session Analysis History")
        for idx, item in enumerate(chat_history[1:], start=1):
            with st.expander(f"{idx}. {item['question']} ({item['row_count']} rows)"):
                st.code(item["validated_sql"], language="sql")
                if item.get("insights"):
                    _render_insights_block(item["insights"])
                if st.button("Load into Main View", key=f"load_hist_{idx}"):
                    st.session_state["latest_analysis"] = item
                    st.rerun()
