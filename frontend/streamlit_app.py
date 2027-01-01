"""Main Streamlit SaaS entry point for DataPilot AI."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run frontend/streamlit_app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from frontend.api_client import APIClientError, DataPilotAPIClient, get_default_api_url
from frontend.pages import (
    ai_analyst,
    analytics_dashboard,
    data_quality,
    data_upload,
    database_explorer,
    home_dashboard,
    reports,
    sql_explorer,
)
from frontend.ui_helpers import apply_saas_theme

PAGES = {
    "Home Dashboard": home_dashboard.render,
    "Data Upload": data_upload.render,
    "Data Quality": data_quality.render,
    "Database Explorer": database_explorer.render,
    "AI Business Analyst": ai_analyst.render,
    "SQL Explorer": sql_explorer.render,
    "Analytics Dashboard": analytics_dashboard.render,
    "Reports": reports.render,
}


def main() -> None:
    """Configure page layout, SaaS sidebar navigation, theme, and active page view."""
    st.set_page_config(
        page_title="DataPilot AI",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.markdown("## DataPilot AI")
        st.caption("Automated Business Data Analytics Agent")

        theme_mode = st.radio("Theme", ["Dark Navy", "Light"], horizontal=True, index=0)
        selected_page = st.radio("Navigation", list(PAGES.keys()), index=0)

        st.divider()
        api_url = st.text_input("FastAPI Backend URL", value=get_default_api_url())
        client = DataPilotAPIClient(base_url=api_url)

        try:
            health = client.health()
            cfg = health.get("config", {})
            st.success("Backend: Connected")
            st.caption(f"Gemini: {'Ready' if cfg.get('gemini_configured') else 'Not Configured'}")
        except APIClientError:
            st.error("Backend: Offline")
            st.caption("Start FastAPI: `uvicorn app.main:app --reload`")

        if st.session_state.get("active_dataset_name"):
            st.caption(f"Dataset: `{st.session_state['active_dataset_name']}`")
        if st.session_state.get("active_table_name"):
            st.caption(f"MySQL Table: `{st.session_state['active_table_name']}`")

    apply_saas_theme(theme_mode)
    PAGES[selected_page](client, theme_mode)


if __name__ == "__main__":
    main()
