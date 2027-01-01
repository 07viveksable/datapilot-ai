"""Plotly automated chart generation service (Phase 7).

Builds interactive Plotly charts strictly from actual query results:
bar, line, pie, scatter, KPI cards, and tables. Never invents data.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from app.services.profiling_service import infer_datetime_series

ChartType = Literal["auto", "bar", "line", "pie", "scatter", "kpi", "table"]
ConcreteChartType = Literal["bar", "line", "pie", "scatter", "kpi", "table"]

_TIME_COLUMN_HINTS = ("date", "month", "year", "week", "day", "quarter", "time", "period")
_PIE_QUESTION_HINTS = ("share", "proportion", "percentage", "breakdown", "distribution", "split")
_SCATTER_QUESTION_HINTS = ("correlation", "relationship", "scatter", "versus", "vs")
_NAVY_PALETTE = ["#0F2942", "#1D6FA5", "#2EA3B7", "#52B788", "#F4A261", "#E76F51", "#6D597A"]


class ChartGenerationError(ValueError):
    """Raised when chart parameters are invalid for the provided query results."""


class GenerateChartRequest(BaseModel):
    """Request payload for generating a Plotly chart from actual query results."""

    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    chart_type: ChartType = "auto"
    x_column: str | None = None
    y_column: str | None = None
    title: str | None = Field(default=None, max_length=200)
    question: str | None = Field(default=None, max_length=500)


def _format_kpi_value(value: Any) -> str:
    """Format numeric or scalar KPI values cleanly for SaaS metric cards."""
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        return f"{value:.2f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def _build_dataframe(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    """Create a DataFrame from query rows and column names, preserving column order."""
    cols = columns or (list(rows[0].keys()) if rows else [])
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=cols)
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            if not pd.api.types.is_bool_dtype(df[col]):
                dt = infer_datetime_series(df[col])
                if dt is not None:
                    df[col] = dt
    return df


def _classify_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify DataFrame columns into datetime, numeric, and categorical buckets."""
    datetime_cols: list[str] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col_name)
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            # Columns named like 'year' or 'month' often act as time axes when numeric
            if any(hint in col_name.lower() for hint in ("year", "month_num")) and len(df) >= 2:
                datetime_cols.append(col_name)
            else:
                numeric_cols.append(col_name)
        else:
            if any(hint in col_name.lower() for hint in _TIME_COLUMN_HINTS) and _looks_ordered_time(series):
                datetime_cols.append(col_name)
            else:
                categorical_cols.append(col_name)

    return {
        "datetime": datetime_cols,
        "numeric": numeric_cols,
        "categorical": categorical_cols,
    }


def _looks_ordered_time(series: pd.Series) -> bool:
    """Detect period strings like '2026-01', '2026-Q1', or 'Jan 2026'."""
    non_null = series.dropna().astype("string")
    if len(non_null) < 2:
        return False
    pattern = re.compile(r"^\d{4}[-/]\d{1,2}|^\d{4}-Q[1-4]|^[A-Za-z]{3,9}\s+\d{4}$")
    return float(non_null.str.match(pattern).mean()) >= 0.8


def build_kpi_cards(rows: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    """Extract KPI metric cards from single-row or aggregated query results."""
    if not rows:
        return []
    first_row = rows[0]
    cols = columns or list(first_row.keys())
    cards: list[dict[str, Any]] = []
    for col in cols[:6]:
        val = first_row.get(col)
        cards.append(
            {
                "label": str(col).replace("_", " ").title(),
                "column": str(col),
                "value": val,
                "formatted_value": _format_kpi_value(val),
            }
        )
    return cards


def recommend_chart_type(
    df: pd.DataFrame,
    question: str | None = None,
    title: str | None = None,
) -> ConcreteChartType:
    """Choose the most suitable Plotly visualization based on actual returned data."""
    if df.empty or len(df.columns) == 0:
        return "table"

    buckets = _classify_columns(df)
    dt_cols = buckets["datetime"]
    num_cols = buckets["numeric"]
    cat_cols = buckets["categorical"]
    hint_text = f"{question or ''} {title or ''}".lower()

    if len(df) == 1 and len(num_cols) >= 1 and len(df.columns) <= 6:
        return "kpi"

    if dt_cols and num_cols and len(df) >= 2:
        return "line"

    if len(num_cols) >= 2 and not cat_cols and len(df) >= 3:
        return "scatter"

    if len(num_cols) >= 2 and any(h in hint_text for h in _SCATTER_QUESTION_HINTS) and len(df) >= 3:
        return "scatter"

    if cat_cols and num_cols:
        if 2 <= len(df) <= 8 and any(h in hint_text for h in _PIE_QUESTION_HINTS):
            non_neg = (pd.to_numeric(df[num_cols[0]], errors="coerce").dropna() >= 0).all()
            if non_neg:
                return "pie"
        if len(df) <= 30:
            return "bar"
        return "table"

    if len(num_cols) == 1 and len(df) <= 30:
        return "bar"

    return "table"


def _apply_base_layout(fig: go.Figure, title: str, x_title: str | None = None, y_title: str | None = None) -> None:
    """Apply consistent SaaS visual styling to Plotly figures."""
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        template="plotly_white",
        font={"family": "Inter, Segoe UI, sans-serif", "size": 12, "color": "#1B2A4A"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin={"l": 48, "r": 24, "t": 56, "b": 48},
        colorway=_NAVY_PALETTE,
    )
    if x_title:
        fig.update_xaxes(title_text=x_title, showgrid=False)
    if y_title:
        fig.update_yaxes(title_text=y_title, gridcolor="#E5E9F0")


def _resolve_axes(
    df: pd.DataFrame,
    chart_type: ConcreteChartType,
    x_column: str | None,
    y_column: str | None,
) -> tuple[str | None, str | None]:
    """Resolve and validate x/y columns for the selected chart type."""
    if x_column and x_column not in df.columns:
        raise ChartGenerationError(f"Requested x_column '{x_column}' is not in query results.")
    if y_column and y_column not in df.columns:
        raise ChartGenerationError(f"Requested y_column '{y_column}' is not in query results.")

    buckets = _classify_columns(df)
    dt_cols = buckets["datetime"]
    num_cols = buckets["numeric"]
    cat_cols = buckets["categorical"]

    if chart_type in ("kpi", "table"):
        return x_column, y_column

    if chart_type == "scatter":
        if len(num_cols) < 2 and not (x_column and y_column):
            return None, None
        x_col = x_column or num_cols[0]
        y_col = y_column or (num_cols[1] if num_cols[1] != x_col else num_cols[0])
        return x_col, y_col

    if chart_type == "line":
        x_col = x_column or (dt_cols[0] if dt_cols else (cat_cols[0] if cat_cols else str(df.columns[0])))
        y_col = y_column or (num_cols[0] if num_cols else None)
        return x_col, y_col

    # bar or pie
    x_col = x_column or (cat_cols[0] if cat_cols else (dt_cols[0] if dt_cols else str(df.columns[0])))
    y_col = y_column or (num_cols[0] if num_cols else None)
    if y_col == x_col and len(num_cols) > 1:
        y_col = num_cols[1]
    return x_col, y_col


def _build_table_figure(df: pd.DataFrame, title: str) -> go.Figure:
    """Build a Plotly interactive table figure from actual rows."""
    if df.empty:
        fig = go.Figure(
            data=[go.Table(header={"values": ["Notice"]}, cells={"values": [["No matching rows returned."]]})]
        )
        _apply_base_layout(fig, title)
        return fig

    headers = [str(col) for col in df.columns]
    cell_values = [
        ["" if pd.isna(v) else str(v) for v in df[col].tolist()]
        for col in df.columns
    ]
    fig = go.Figure(
        data=[
            go.Table(
                header={
                    "values": headers,
                    "fill_color": "#0F2942",
                    "font": {"color": "white", "size": 12},
                    "align": "left",
                },
                cells={
                    "values": cell_values,
                    "fill_color": [["#F8FAFC", "#FFFFFF"] * ((len(df) + 1) // 2)],
                    "align": "left",
                },
            )
        ]
    )
    _apply_base_layout(fig, title)
    return fig


def generate_chart(
    rows: list[dict[str, Any]],
    columns: list[str] | None = None,
    chart_type: ChartType = "auto",
    x_column: str | None = None,
    y_column: str | None = None,
    title: str | None = None,
    question: str | None = None,
) -> dict[str, Any]:
    """Generate a Plotly figure and KPI cards strictly from actual query results."""
    cols = columns or (list(rows[0].keys()) if rows else [])
    df = _build_dataframe(rows, cols)

    recommended = recommend_chart_type(df, question=question, title=title)
    target_type: ConcreteChartType = recommended if chart_type == "auto" else chart_type
    fallback_reason: str | None = None

    if df.empty:
        target_type = "table"
        fallback_reason = "Query returned 0 rows; displaying empty table state."

    x_col, y_col = _resolve_axes(df, target_type, x_column, y_column)

    if target_type in ("bar", "line", "pie") and (x_col is None or y_col is None):
        target_type = "table"
        fallback_reason = "Chart requires at least one category/time column and one numeric column; showing table."
    elif target_type == "scatter" and (x_col is None or y_col is None):
        target_type = "table"
        fallback_reason = "Scatter plot requires two numeric columns; showing table."
    elif target_type == "pie" and y_col is not None:
        y_vals = pd.to_numeric(df[y_col], errors="coerce").dropna()
        if (y_vals < 0).any() or float(y_vals.sum()) <= 0:
            target_type = "bar"
            fallback_reason = "Pie chart requires non-negative positive values; switched to bar chart."

    chart_title = (title or question or "Query Results Visualization").strip()[:120]
    kpi_cards = build_kpi_cards(rows, cols) if target_type == "kpi" or len(rows) == 1 else []

    if target_type == "kpi":
        first_card = kpi_cards[0] if kpi_cards else {"label": "Result", "value": 0}
        numeric_val = first_card["value"] if isinstance(first_card["value"], (int, float)) else 0
        fig = go.Figure(
            go.Indicator(
                mode="number",
                value=numeric_val,
                title={"text": first_card["label"]},
                number={"valueformat": ",.2f" if isinstance(numeric_val, float) else ","},
            )
        )
        _apply_base_layout(fig, chart_title)
    elif target_type == "bar" and x_col and y_col:
        fig = go.Figure(
            data=[go.Bar(x=df[x_col].astype(str).tolist(), y=df[y_col].tolist(), marker_color="#1D6FA5")]
        )
        _apply_base_layout(fig, chart_title, x_title=x_col, y_title=y_col)
    elif target_type == "line" and x_col and y_col:
        ordered = df.sort_values(by=x_col)
        x_vals = [v.isoformat() if hasattr(v, "isoformat") else v for v in ordered[x_col].tolist()]
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=x_vals,
                    y=ordered[y_col].tolist(),
                    mode="lines+markers",
                    line={"color": "#0F2942", "width": 2.5},
                    marker={"size": 7, "color": "#2EA3B7"},
                )
            ]
        )
        _apply_base_layout(fig, chart_title, x_title=x_col, y_title=y_col)
    elif target_type == "pie" and x_col and y_col:
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=df[x_col].astype(str).tolist(),
                    values=df[y_col].tolist(),
                    hole=0.35,
                )
            ]
        )
        _apply_base_layout(fig, chart_title)
    elif target_type == "scatter" and x_col and y_col:
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=df[x_col].tolist(),
                    y=df[y_col].tolist(),
                    mode="markers",
                    marker={"size": 9, "color": "#1D6FA5", "opacity": 0.8},
                )
            ]
        )
        _apply_base_layout(fig, chart_title, x_title=x_col, y_title=y_col)
    else:
        target_type = "table"
        fig = _build_table_figure(df, chart_title)

    return {
        "chart_type": target_type,
        "recommended_type": recommended,
        "title": chart_title,
        "x_column": x_col,
        "y_column": y_col,
        "row_count": int(len(df)),
        "kpi_cards": kpi_cards,
        "fallback_reason": fallback_reason,
        "figure_json": json.loads(fig.to_json()),
    }
