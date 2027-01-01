"""Data Upload page for DataPilot AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, DataPilotAPIClient
from frontend.ui_helpers import render_empty_state, render_kpi_row, render_page_header


def render(client: DataPilotAPIClient, theme_mode: str = "Dark Navy") -> None:
    """Render the CSV/XLSX upload and preview page."""
    del theme_mode
    render_page_header(
        "Data Upload",
        "Upload CSV or Excel (.xlsx) datasets. Your original file is always preserved untouched.",
    )

    col_upload, col_opts = st.columns([2.2, 1])
    with col_opts:
        preview_rows = st.slider("Preview rows", min_value=10, max_value=20, value=15)

    with col_upload:
        uploaded_file = st.file_uploader(
            "Choose a CSV or XLSX business dataset",
            type=["csv", "xlsx"],
            accept_multiple_files=False,
        )

    if uploaded_file is not None:
        if st.button("Upload & Preview Dataset", type="primary", use_container_width=True):
            try:
                with st.spinner("Validating and parsing dataset..."):
                    res = client.upload_dataset(
                        filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                        preview_rows=preview_rows,
                    )
                st.session_state["active_dataset_id"] = res["dataset_id"]
                st.session_state["active_dataset_name"] = res["original_filename"]
                st.session_state["last_upload_preview"] = res
                st.success(f"Uploaded '{res['original_filename']}' (ID: {res['dataset_id']}).")
            except APIClientError as exc:
                st.error(str(exc))

    # Show existing datasets selector
    try:
        datasets = client.list_datasets().get("datasets", [])
    except APIClientError as exc:
        st.error(str(exc))
        return

    if not datasets:
        render_empty_state(
            "No datasets uploaded yet",
            "Select a CSV or XLSX file above and click 'Upload & Preview Dataset' to begin.",
        )
        return

    st.divider()
    options_map = {
        f"{d['original_filename']} ({d['dataset_id']})": d["dataset_id"]
        for d in datasets
    }
    labels = list(options_map.keys())
    default_idx = 0
    active_id = st.session_state.get("active_dataset_id")
    for idx, label in enumerate(labels):
        if options_map[label] == active_id:
            default_idx = idx
            break

    selected_label = st.selectbox("Active Dataset", labels, index=default_idx)
    selected_id = options_map[selected_label]
    selected_meta = next(d for d in datasets if d["dataset_id"] == selected_id)
    st.session_state["active_dataset_id"] = selected_id
    st.session_state["active_dataset_name"] = selected_meta["original_filename"]

    render_kpi_row(
        [
            {"label": "Filename", "formatted_value": selected_meta["original_filename"]},
            {"label": "Rows", "formatted_value": f"{selected_meta['row_count']:,}"},
            {"label": "Columns", "formatted_value": f"{selected_meta['column_count']:,}"},
            {"label": "File Size", "formatted_value": f"{selected_meta['file_size_kb']} KB"},
        ]
    )

    version_choices = ["original"]
    if selected_meta.get("has_cleaned_copy"):
        version_choices.append("cleaned")
    version = st.radio("Dataset Version to Preview", version_choices, horizontal=True)

    try:
        with st.spinner("Loading dataset preview..."):
            preview_data = client.preview_dataset(
                dataset_id=selected_id,
                rows=preview_rows,
                version=version,
            )
        st.subheader(f"First {preview_data['preview_row_count']} Rows ({version.title()})")
        st.dataframe(pd.DataFrame(preview_data["preview"]), use_container_width=True)
    except APIClientError as exc:
        st.error(str(exc))
