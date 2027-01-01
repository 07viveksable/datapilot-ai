"""Shared SaaS UI components, Light/Dark Navy themes, and Plotly rendering helpers."""

from __future__ import annotations

import html
import json
from typing import Any

import plotly.io as pio
import streamlit as st


def apply_saas_theme(theme_mode: str = "Dark Navy") -> None:
    """Inject clean SaaS styling for either Light or Dark Navy theme."""
    is_dark = theme_mode == "Dark Navy"

    if is_dark:
        bg_main = "#0B1528"
        bg_sidebar = "#071020"
        card_bg = "#12213D"
        card_border = "#1F365D"
        text_primary = "#F1F5F9"
        text_muted = "#94A3B8"
        accent = "#38BDF8"
    else:
        bg_main = "#F6F8FC"
        bg_sidebar = "#0F2942"
        card_bg = "#FFFFFF"
        card_border = "#E2E8F0"
        text_primary = "#0F172A"
        text_muted = "#475569"
        accent = "#1D6FA5"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg_main};
            color: {text_primary};
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {card_border};
        }}
        section[data-testid="stSidebar"] * {{
            color: #F1F5F9;
        }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] textarea,
        section[data-testid="stSidebar"] [data-testid="stAlert"] * {{
            color: #0F172A !important;
        }}
        section[data-testid="stSidebar"] code {{
            background-color: #1E293B;
            color: #38BDF8 !important;
        }}
        .dp-hero {{
            background: linear-gradient(135deg, #0F2942 0%, #1D4E89 100%);
            padding: 1.35rem 1.6rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
        }}
        .dp-hero h2 {{
            margin: 0 0 0.25rem 0;
            font-size: 1.5rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .dp-hero p {{
            margin: 0;
            color: #CBD5E1;
            font-size: 0.95rem;
        }}
        .dp-card {{
            background-color: {card_bg};
            border: 1px solid {card_border};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }}
        .dp-kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {text_muted};
            margin-bottom: 0.25rem;
        }}
        .dp-kpi-value {{
            font-size: 1.5rem;
            font-weight: 700;
            color: {accent};
        }}
        .dp-empty {{
            background-color: {card_bg};
            border: 1px dashed {card_border};
            border-radius: 10px;
            padding: 1.5rem;
            text-align: center;
            color: {text_muted};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent SaaS banner header at the top of each page."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f'<div class="dp-hero"><h2>{safe_title}</h2><p>{safe_sub}</p></div>',
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[dict[str, Any]]) -> None:
    """Render up to 4 styled KPI cards in a responsive horizontal row."""
    if not cards:
        return
    display_cards = cards[:4]
    cols = st.columns(len(display_cards))
    for col, card in zip(cols, display_cards, strict=False):
        label = html.escape(str(card.get("label", "Metric")))
        value = html.escape(str(card.get("formatted_value", card.get("value", "N/A"))))
        with col:
            st.markdown(
                f'<div class="dp-card"><div class="dp-kpi-label">{label}</div>'
                f'<div class="dp-kpi-value">{value}</div></div>',
                unsafe_allow_html=True,
            )


def render_empty_state(title: str, message: str) -> None:
    """Render an informative empty state card."""
    st.markdown(
        f'<div class="dp-empty"><strong>{html.escape(title)}</strong><br/>{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def render_plotly_figure(figure_json: dict[str, Any], theme_mode: str = "Dark Navy") -> None:
    """Reconstruct and render an interactive Plotly chart from backend figure JSON."""
    fig = pio.from_json(json.dumps(figure_json))
    if theme_mode == "Dark Navy":
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#12213D",
            font={"color": "#F1F5F9"},
        )
    st.plotly_chart(fig, use_container_width=True)
