"""Data Quality & Cleaning page for DataPilot AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, DataPilotAPIClient
from frontend.ui_helpers import render_empty_state, render_kpi_row, render_page_header


def render(client: DataPilotAPIClient, theme_mode: str = "Dark Navy") -> None:
    """Render automated data profiling and non-destructive cleaning controls."""
    del theme_mode
    render_page_header(
        "Data Quality & Cleaning",
        "Inspect data quality issues, preview cleaning changes safely, and create a cleaned copy without altering your original dataset.",
    )

    try:
        datasets = client.list_datasets().get("datasets", [])
    except APIClientError as exc:
        st.error(str(exc))
        return

    if not datasets:
        render_empty_state(
            "No dataset available to profile",
            "Go to Data Upload first to upload a CSV or Excel dataset.",
        )
        return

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

    selected_label = st.selectbox("Select Dataset", labels, index=default_idx)
    dataset_id = options_map[selected_label]
    selected_meta = next(d for d in datasets if d["dataset_id"] == dataset_id)
    st.session_state["active_dataset_id"] = dataset_id
    st.session_state["active_dataset_name"] = selected_meta["original_filename"]

    version_choices = ["original", "cleaned"] if selected_meta.get("has_cleaned_copy") else ["original"]
    profile_version = st.radio("Profile Version", version_choices, horizontal=True)

    try:
        with st.spinner("Profiling dataset quality..."):
            profile = client.profile_dataset(dataset_id, version=profile_version)
    except APIClientError as exc:
        st.error(str(exc))
        return

    summary = profile["summary"]
    issues = profile["issues"]

    render_kpi_row(
        [
            {"label": "Quality Score", "formatted_value": f"{summary['quality_score']}/100"},
            {"label": "Missing Cells", "formatted_value": f"{summary['total_missing_cells']:,}"},
            {"label": "Duplicate Rows", "formatted_value": f"{summary['duplicate_rows']:,}"},
            {
                "label": "Type / Name Issues",
                "formatted_value": f"{summary['incorrect_data_types_count'] + summary['inconsistent_column_names_count']:,}",
            },
        ]
    )

    tab_issues, tab_columns = st.tabs(["Detected Issues", "Column Profiles"])
    with tab_issues:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Missing Values by Column**")
            if issues["missing_values"]:
                st.dataframe(pd.DataFrame(issues["missing_values"]), use_container_width=True, hide_index=True)
            else:
                st.success("No missing values detected.")

            st.markdown("**Incorrect Data Types**")
            if issues["incorrect_data_types"]:
                st.dataframe(pd.DataFrame(issues["incorrect_data_types"]), use_container_width=True, hide_index=True)
            else:
                st.success("All column types look consistent.")

            st.markdown("**Empty Columns**")
            if issues["empty_columns"]:
                st.warning(", ".join(issues["empty_columns"]))
            else:
                st.success("No completely empty columns.")

        with col_b:
            st.markdown("**Inconsistent Column Names**")
            if issues["inconsistent_column_names"]:
                st.dataframe(pd.DataFrame(issues["inconsistent_column_names"]), use_container_width=True, hide_index=True)
            else:
                st.success("All column names follow clean snake_case.")

            st.markdown("**Potential Outliers (IQR Method)**")
            if issues["potential_outliers"]:
                st.dataframe(pd.DataFrame(issues["potential_outliers"]), use_container_width=True, hide_index=True)
            else:
                st.success("No extreme numeric outliers detected.")

    with tab_columns:
        st.dataframe(pd.DataFrame(profile["columns"]), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Configure & Preview Cleaning Operations")
    c1, c2, c3 = st.columns(3)
    with c1:
        std_names = st.checkbox("Standardize column names (snake_case)", value=True)
        drop_empty = st.checkbox("Drop completely empty columns", value=True)
    with c2:
        trim_ws = st.checkbox("Trim extra whitespace", value=True)
        remove_dups = st.checkbox("Remove exact duplicate rows", value=True)
    with c3:
        convert_types = st.checkbox("Fix numeric & date data types", value=True)
        outlier_strategy = st.selectbox("Outlier handling", ["keep", "cap_iqr"], index=0)

    m1, m2 = st.columns(2)
    with m1:
        missing_num = st.selectbox(
            "Missing numeric values",
            ["keep", "median", "mean", "zero", "drop_rows"],
            index=0,
        )
    with m2:
        missing_cat = st.selectbox(
            "Missing categorical values",
            ["keep", "mode", "unknown", "drop_rows"],
            index=0,
        )

    options = {
        "standardize_column_names": std_names,
        "drop_empty_columns": drop_empty,
        "trim_whitespace": trim_ws,
        "remove_duplicates": remove_dups,
        "convert_dtypes": convert_types,
        "missing_numeric_strategy": missing_num,
        "missing_categorical_strategy": missing_cat,
        "outlier_strategy": outlier_strategy,
        "preview_rows": 15,
    }

    btn_preview, btn_apply = st.columns(2)
    with btn_preview:
        if st.button("Preview Cleaning Changes", use_container_width=True):
            try:
                with st.spinner("Simulating cleaning operations..."):
                    st.session_state["cleaning_preview_result"] = client.preview_cleaning(dataset_id, options)
            except APIClientError as exc:
                st.error(str(exc))

    with btn_apply:
        if st.button("Apply Cleaning (Create Cleaned Copy)", type="primary", use_container_width=True):
            try:
                with st.spinner("Creating cleaned copy while preserving original..."):
                    applied = client.apply_cleaning(dataset_id, options)
                st.session_state["cleaning_preview_result"] = applied
                st.success("Cleaned copy created successfully! Original dataset was preserved untouched.")
            except APIClientError as exc:
                st.error(str(exc))

    clean_res = st.session_state.get("cleaning_preview_result")
    if clean_res and clean_res.get("dataset_id") == dataset_id:
        sum_info = clean_res["summary"]
        st.info(
            f"Mode: `{clean_res['mode']}` | Before: {sum_info['before_shape']['rows']}×{sum_info['before_shape']['columns']} "
            f"→ After: {sum_info['after_shape']['rows']}×{sum_info['after_shape']['columns']} | "
            f"Operations applied: {sum_info['operations_count']}"
        )
        if sum_info["operations"]:
            st.json(sum_info["operations"], expanded=False)
        st.dataframe(pd.DataFrame(clean_res["preview"]), use_container_width=True)
