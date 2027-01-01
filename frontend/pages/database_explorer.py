"""Database Explorer page for DataPilot AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, DataPilotAPIClient
from frontend.ui_helpers import render_empty_state, render_kpi_row, render_page_header


def render(client: DataPilotAPIClient, theme_mode: str = "Dark Navy") -> None:
    """Render MySQL connectivity, dataset-to-table loading, and schema inspection."""
    del theme_mode
    render_page_header(
        "Database Explorer",
        "Store cleaned datasets in MySQL automatically and inspect available tables and column schemas.",
    )

    try:
        db_info = client.database_status()
        st.success(
            f"Connected to `{db_info.get('dialect')}` database `{db_info.get('database')}` "
            f"(Server: {db_info.get('server_version') or 'active'})."
        )
    except APIClientError as exc:
        st.error(str(exc))
        st.info("Start MySQL and verify DB_HOST, DB_PORT, DB_NAME, DB_USER, and DB_PASSWORD in your .env file.")
        return

    # Section 1: Load uploaded dataset into MySQL
    st.subheader("Store Dataset in MySQL")
    try:
        datasets = client.list_datasets().get("datasets", [])
    except APIClientError as exc:
        st.error(str(exc))
        datasets = []

    if datasets:
        options_map = {
            f"{d['original_filename']} ({d['dataset_id']})": d
            for d in datasets
        }
        labels = list(options_map.keys())
        default_idx = 0
        active_id = st.session_state.get("active_dataset_id")
        for idx, label in enumerate(labels):
            if options_map[label]["dataset_id"] == active_id:
                default_idx = idx
                break

        selected_label = st.selectbox("Dataset to Load", labels, index=default_idx)
        selected_meta = options_map[selected_label]

        c1, c2, c3 = st.columns(3)
        with c1:
            version_opts = ["cleaned", "original"] if selected_meta.get("has_cleaned_copy") else ["original"]
            version = st.selectbox("Source Version", version_opts)
        with c2:
            custom_table = st.text_input(
                "Target MySQL Table Name (optional)",
                placeholder="Leave blank to auto-name from filename",
            )
        with c3:
            if_exists = st.selectbox(
                "If Table Already Exists",
                ["auto_rename", "fail", "replace"],
                index=0,
            )

        if st.button("Load Dataset into MySQL", type="primary"):
            try:
                with st.spinner("Creating table and inserting rows into MySQL..."):
                    loaded = client.load_dataset_to_db(
                        dataset_id=selected_meta["dataset_id"],
                        version=version,
                        table_name=custom_table.strip() or None,
                        if_exists=if_exists,
                    )
                st.session_state["active_table_name"] = loaded["table_name"]
                st.success(
                    f"Loaded {loaded['rows_inserted']:,} rows into table `{loaded['table_name']}`."
                )
            except APIClientError as exc:
                st.error(str(exc))
    else:
        render_empty_state(
            "No uploaded datasets yet",
            "Upload a dataset on the Data Upload page first to load it into MySQL.",
        )

    st.divider()
    st.subheader("Available MySQL Tables & Schemas")
    try:
        tables = client.list_tables().get("tables", [])
    except APIClientError as exc:
        st.error(str(exc))
        return

    if not tables:
        render_empty_state(
            "No tables found in database",
            "Load a dataset above to create your first analytics table.",
        )
        return

    table_names = [t["table_name"] for t in tables]
    selected_table = st.selectbox("Inspect Table Schema", table_names)
    st.session_state["active_table_name"] = selected_table

    tbl_info = next(t for t in tables if t["table_name"] == selected_table)
    render_kpi_row(
        [
            {"label": "Table Name", "formatted_value": tbl_info["table_name"]},
            {"label": "Total Rows", "formatted_value": f"{tbl_info['row_count']:,}"},
            {"label": "Columns", "formatted_value": f"{tbl_info['column_count']:,}"},
        ]
    )
    st.dataframe(pd.DataFrame(tbl_info["columns"]), use_container_width=True, hide_index=True)
