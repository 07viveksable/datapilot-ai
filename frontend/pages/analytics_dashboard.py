"""Analytics Dashboard page for DataPilot AI."""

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
    """Render an interactive visual analytics dashboard over live MySQL tables."""
    render_page_header(
        "Analytics Dashboard",
        "Explore KPIs and interactive Plotly visualizations directly from your MySQL analytics tables.",
    )

    try:
        tables = client.list_tables().get("tables", [])
    except APIClientError as exc:
        st.error(str(exc))
        return

    if not tables:
        render_empty_state(
            "No database tables available",
            "Load a dataset into MySQL on the Database Explorer page to build dashboard visuals.",
        )
        return

    table_names = [t["table_name"] for t in tables]
    active_tbl = st.session_state.get("active_table_name")
    default_idx = table_names.index(active_tbl) if active_tbl in table_names else 0
    selected_tbl = st.selectbox("Select Analytics Table", table_names, index=default_idx)
    tbl_meta = next(t for t in tables if t["table_name"] == selected_tbl)
    st.session_state["active_table_name"] = selected_tbl

    all_cols = [c["name"] for c in tbl_meta["columns"]]
    numeric_cols = [
        c["name"]
        for c in tbl_meta["columns"]
        if any(tok in c["type"].upper() for tok in ("INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC", "REAL"))
    ]

    render_kpi_row(
        [
            {"label": "Active Table", "formatted_value": selected_tbl},
            {"label": "Total Records", "formatted_value": f"{tbl_meta['row_count']:,}"},
            {"label": "Total Columns", "formatted_value": f"{tbl_meta['column_count']:,}"},
            {"label": "Numeric Metrics", "formatted_value": f"{len(numeric_cols):,}"},
        ]
    )

    st.subheader("Interactive Chart Builder")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        group_col = st.selectbox("Dimension (X-Axis)", all_cols, index=0)
    with c2:
        metric_col = st.selectbox(
            "Metric (Y-Axis)",
            numeric_cols if numeric_cols else all_cols,
            index=0,
        )
    with c3:
        agg_choices = ["SUM", "AVG", "COUNT", "MAX", "MIN"] if numeric_cols else ["COUNT"]
        agg_fn = st.selectbox("Aggregation", agg_choices, index=0)
    with c4:
        chart_kind = st.selectbox("Chart Type", ["bar", "line", "pie", "scatter"], index=0)

    top_n = st.slider("Top Rows", min_value=5, max_value=50, value=15)

    if st.button("Build Dashboard Chart", type="primary"):
        if chart_kind == "scatter" and numeric_cols:
            sql = f"SELECT {group_col}, {metric_col} FROM {selected_tbl} LIMIT {top_n}"
        else:
            alias = f"{agg_fn.lower()}_{metric_col}"
            sql = (
                f"SELECT {group_col}, {agg_fn}({metric_col}) AS {alias} "
                f"FROM {selected_tbl} GROUP BY {group_col} ORDER BY {alias} DESC LIMIT {top_n}"
            )
        try:
            with st.spinner("Querying database and rendering chart..."):
                exec_res = client.execute_sql(sql)
                chart_res = client.generate_chart(
                    rows=exec_res["rows"],
                    columns=exec_res["columns"],
                    chart_type=chart_kind,
                    title=f"{agg_fn}({metric_col}) by {group_col}",
                )
            st.session_state["dashboard_chart_result"] = {
                "exec": exec_res,
                "chart": chart_res,
            }
        except APIClientError as exc:
            st.error(str(exc))

    dash_res = st.session_state.get("dashboard_chart_result")
    if dash_res:
        render_plotly_figure(dash_res["chart"]["figure_json"], theme_mode=theme_mode)
        with st.expander("Underlying SQL & Data"):
            st.code(dash_res["exec"]["validated_sql"], language="sql")
            st.dataframe(pd.DataFrame(dash_res["exec"]["rows"]), use_container_width=True)
