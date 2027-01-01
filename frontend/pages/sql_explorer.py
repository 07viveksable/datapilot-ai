"""SQL Explorer page for DataPilot AI."""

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


def render(client: DataPilotAPIClient, theme_mode: str = "Dark Navy") -> None:
    """Render safe SQL validation, read-only execution, and visualization explorer."""
    render_page_header(
        "SQL Explorer",
        "Write or inspect read-only SELECT queries. Every query is validated by SQLGlot before running against MySQL.",
    )

    try:
        tables = client.list_tables().get("tables", [])
    except APIClientError as exc:
        st.error(str(exc))
        return

    if not tables:
        render_empty_state(
            "No tables available to query",
            "Load a cleaned dataset into MySQL on the Database Explorer page first.",
        )
        return

    table_names = [t["table_name"] for t in tables]
    default_tbl = st.session_state.get("active_table_name")
    default_idx = table_names.index(default_tbl) if default_tbl in table_names else 0
    selected_tbl = st.selectbox("Reference Table Schema", table_names, index=default_idx)
    tbl_meta = next(t for t in tables if t["table_name"] == selected_tbl)

    with st.expander(f"Columns in `{selected_tbl}` ({tbl_meta['row_count']:,} rows)", expanded=False):
        st.dataframe(pd.DataFrame(tbl_meta["columns"]), use_container_width=True, hide_index=True)

    default_sql = st.session_state.get(
        "sql_explorer_query",
        f"SELECT * FROM {selected_tbl} LIMIT 25",
    )
    sql_text = st.text_area("Read-Only SQL Query (SELECT only)", value=default_sql, height=130)
    st.session_state["sql_explorer_query"] = sql_text

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Validate SQL (SQLGlot)", use_container_width=True):
            try:
                val = client.validate_sql(sql_text)
                st.success(
                    f"Valid read-only SELECT query (Tables: {', '.join(val['tables_used'])}, "
                    f"Limit: {val['applied_limit']})."
                )
                st.code(val["validated_sql"], language="sql")
            except APIClientError as exc:
                st.error(f"SQL Validation Failed: {exc}")

    with b2:
        if st.button("Execute Query (Read-Only)", type="primary", use_container_width=True):
            try:
                with st.spinner("Validating and executing query..."):
                    res = client.execute_sql(sql_text)
                st.session_state["sql_explorer_result"] = res
            except APIClientError as exc:
                st.error(str(exc))

    exec_res = st.session_state.get("sql_explorer_result")
    if exec_res:
        render_kpi_row(
            [
                {"label": "Rows Returned", "formatted_value": f"{exec_res['row_count']:,}"},
                {"label": "Columns", "formatted_value": f"{len(exec_res['columns']):,}"},
                {"label": "Execution Time", "formatted_value": f"{exec_res['execution_time_ms']} ms"},
                {"label": "Row Limit", "formatted_value": f"{exec_res['applied_limit']:,}"},
            ]
        )
        st.code(exec_res["validated_sql"], language="sql")

        if exec_res.get("rows"):
            tab_table, tab_chart = st.tabs(["Result Table", "Quick Chart"])
            with tab_table:
                st.dataframe(pd.DataFrame(exec_res["rows"]), use_container_width=True)
            with tab_chart:
                try:
                    chart = client.generate_chart(
                        rows=exec_res["rows"],
                        columns=exec_res["columns"],
                        chart_type="auto",
                        title=f"Query Results ({selected_tbl})",
                    )
                    render_plotly_figure(chart["figure_json"], theme_mode=theme_mode)
                except APIClientError as exc:
                    st.warning(str(exc))
        else:
            st.info("Query executed successfully and returned 0 rows.")
