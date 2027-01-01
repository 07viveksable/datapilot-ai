"""CSV and PDF business report generation service (Phase 8).

Exports query results to CSV and generates formatted PDF business reports
containing dataset metadata, generation date, KPIs, rendered chart visuals,
structured insights, executed SQL, and a data table preview.
"""

from __future__ import annotations

import io
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from app.services.chart_service import build_kpi_cards, generate_chart
from app.utils.config import Settings, get_settings
from app.utils.security import sanitize_filename

_ALLOWED_REPORT_EXTENSIONS = {".csv", ".pdf"}
_PALETTE_RGB = [
    (15, 41, 66),
    (29, 111, 165),
    (46, 163, 183),
    (82, 183, 136),
    (244, 162, 97),
    (231, 111, 81),
    (109, 89, 122),
]


class ReportGenerationError(ValueError):
    """Raised when a report cannot be created from the provided inputs."""


class ReportNotFoundError(FileNotFoundError):
    """Raised when a requested report file does not exist."""


class ExportCSVRequest(BaseModel):
    """Request payload for exporting query results to CSV."""

    dataset_name: str = Field(default="dataset", min_length=1, max_length=120)
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)


class GeneratePDFReportRequest(BaseModel):
    """Request payload for generating a downloadable PDF business report."""

    dataset_name: str = Field(default="dataset", min_length=1, max_length=120)
    question: str = Field(default="Business Analytics Summary", min_length=1, max_length=1000)
    report_title: str = Field(
        default="DataPilot AI - Business Analytics Report",
        min_length=1,
        max_length=200,
    )
    validated_sql: str | None = Field(default=None, max_length=5000)
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    column_summaries: list[dict[str, Any]] = Field(default_factory=list)
    kpi_cards: list[dict[str, Any]] = Field(default_factory=list)
    chart: dict[str, Any] | None = None
    insights: dict[str, Any] | None = None


def _pdf_safe_text(value: Any) -> str:
    """Normalize Unicode punctuation and encode safely for core Latin-1 PDF fonts."""
    text = "" if value is None else str(value)
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u20b9": "INR ",
        "\u20ac": "EUR ",
        "\u00a3": "GBP ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _reports_root(reports_dir: Path | None, settings: Settings | None) -> Path:
    cfg = settings or get_settings()
    root = reports_dir or cfg.REPORTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def _build_report_filename(dataset_name: str, extension: str) -> str:
    stem = sanitize_filename(Path(dataset_name).stem or dataset_name)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:6]
    return f"{stem}_{stamp}_{short_id}{extension}"


def export_results_to_csv(
    dataset_name: str,
    rows: list[dict[str, Any]],
    columns: list[str] | None = None,
    reports_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Export query results to a UTF-8 BOM CSV file inside the reports directory."""
    cols = columns or (list(rows[0].keys()) if rows else [])
    if not rows and not cols:
        raise ReportGenerationError("Cannot export an empty CSV without rows or columns.")

    target_dir = _reports_root(reports_dir, settings)
    filename = _build_report_filename(dataset_name, ".csv")
    file_path = target_dir / filename

    df = pd.DataFrame(rows, columns=cols) if cols else pd.DataFrame(rows)
    df.to_csv(file_path, index=False, encoding="utf-8-sig")

    return {
        "filename": filename,
        "format": "csv",
        "dataset_name": dataset_name,
        "generated_at": datetime.now(UTC).isoformat(),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "file_size_bytes": int(file_path.stat().st_size),
        "download_url": f"/api/v1/reports/{filename}/download",
    }


def _extract_kpis(
    rows: list[dict[str, Any]],
    columns: list[str],
    column_summaries: list[dict[str, Any]],
    explicit_kpis: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build concise KPI cards from explicit KPIs, single-row results, or column summaries."""
    cards: list[dict[str, str]] = []
    if explicit_kpis:
        for item in explicit_kpis[:4]:
            cards.append(
                {
                    "label": str(item.get("label", "Metric")),
                    "value": str(item.get("formatted_value", item.get("value", "N/A"))),
                }
            )
        return cards

    if len(rows) == 1:
        for item in build_kpi_cards(rows, columns)[:4]:
            cards.append({"label": item["label"], "value": str(item["formatted_value"])})
        return cards

    cards.append({"label": "Rows Returned", "value": f"{len(rows):,}"})
    cards.append({"label": "Columns", "value": f"{len(columns):,}"})

    for col_sum in column_summaries:
        if len(cards) >= 4:
            break
        if col_sum.get("role") == "numeric" and col_sum.get("sum") is not None:
            col_label = str(col_sum.get("name", "Metric")).replace("_", " ").title()
            cards.append({"label": f"Total {col_label}", "value": f"{col_sum['sum']:,.2f}"})

    return cards[:4]


def _render_chart_png_bytes(
    chart_info: dict[str, Any],
    rows: list[dict[str, Any]],
) -> bytes | None:
    """Render a clean chart image from actual query results for embedding into PDFs."""
    chart_type = chart_info.get("chart_type")
    x_col = chart_info.get("x_column")
    y_col = chart_info.get("y_column")
    if not rows or chart_type in ("table", "kpi", None) or not x_col or not y_col:
        return None

    df = pd.DataFrame(rows)
    if x_col not in df.columns or y_col not in df.columns:
        return None

    df = df[[x_col, y_col]].dropna().head(15)
    if df.empty:
        return None

    y_numeric = pd.to_numeric(df[y_col], errors="coerce")
    valid_mask = y_numeric.notna()
    df = df[valid_mask].copy()
    if df.empty:
        return None
    df[y_col] = y_numeric[valid_mask].astype(float)

    width, height = 960, 420
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    title = _pdf_safe_text(chart_info.get("title") or f"{y_col} by {x_col}")[:80]
    draw.text((36, 16), title, fill=(15, 41, 66))

    plot_left, plot_top, plot_right, plot_bottom = 90, 56, width - 40, height - 70
    plot_w = plot_right - plot_left
    plot_h = plot_bottom - plot_top

    if chart_type == "pie":
        values = [max(0.0, float(v)) for v in df[y_col].tolist()]
        total = sum(values)
        if total <= 0:
            return None
        cx, cy, r = 240, 225, 145
        bbox = [cx - r, cy - r, cx + r, cy + r]
        start_angle = -90.0
        for idx, (label, val) in enumerate(zip(df[x_col].astype(str), values, strict=False)):
            sweep = (val / total) * 360.0
            color = _PALETTE_RGB[idx % len(_PALETTE_RGB)]
            draw.pieslice(bbox, start=start_angle, end=start_angle + sweep, fill=color, outline=(255, 255, 255))
            start_angle += sweep

            ly = 80 + idx * 24
            if ly < height - 30:
                draw.rectangle([440, ly, 456, ly + 14], fill=color)
                pct = (val / total) * 100
                draw.text((466, ly), _pdf_safe_text(f"{label[:28]} ({pct:.1f}%)"), fill=(30, 41, 59))
    else:
        # Axes and horizontal gridlines
        draw.line([(plot_left, plot_top), (plot_left, plot_bottom), (plot_right, plot_bottom)], fill=(148, 163, 184), width=2)
        y_vals = df[y_col].tolist()
        min_y = min(0.0, min(y_vals))
        max_y = max(y_vals)
        span_y = max(max_y - min_y, 1e-6)

        for step in range(5):
            gy = plot_bottom - int((step / 4) * plot_h)
            draw.line([(plot_left, gy), (plot_right, gy)], fill=(226, 232, 240), width=1)
            tick_val = min_y + (step / 4) * span_y
            draw.text((12, gy - 6), f"{tick_val:,.1f}", fill=(100, 116, 139))

        if chart_type == "scatter":
            x_vals = pd.to_numeric(df[x_col], errors="coerce").fillna(0.0).tolist()
            min_x, max_x = min(x_vals), max(x_vals)
            span_x = max(max_x - min_x, 1e-6)
            for xv, yv in zip(x_vals, y_vals, strict=False):
                px = plot_left + int(((xv - min_x) / span_x) * (plot_w - 20)) + 10
                py = plot_bottom - int(((yv - min_y) / span_y) * plot_h)
                draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(29, 111, 165))
        elif chart_type == "line":
            n = len(y_vals)
            points: list[tuple[int, int]] = []
            for idx, yv in enumerate(y_vals):
                px = plot_left + (int((idx / max(n - 1, 1)) * (plot_w - 40)) + 20)
                py = plot_bottom - int(((yv - min_y) / span_y) * plot_h)
                points.append((px, py))
                label = _pdf_safe_text(str(df[x_col].iloc[idx]))[:10]
                if n <= 8 or idx % max(1, n // 6) == 0:
                    draw.text((px - 18, plot_bottom + 10), label, fill=(71, 85, 105))
            if len(points) >= 2:
                draw.line(points, fill=(15, 41, 66), width=3)
            for px, py in points:
                draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(46, 163, 183))
        else:
            # Bar chart
            n = len(y_vals)
            slot_w = plot_w / max(n, 1)
            bar_w = max(12, min(56, int(slot_w * 0.65)))
            zero_y = plot_bottom - int(((0.0 - min_y) / span_y) * plot_h)
            for idx, (label, yv) in enumerate(zip(df[x_col].astype(str), y_vals, strict=False)):
                cx = plot_left + int((idx + 0.5) * slot_w)
                x0, x1 = cx - bar_w // 2, cx + bar_w // 2
                py = plot_bottom - int(((yv - min_y) / span_y) * plot_h)
                top_y, bot_y = min(py, zero_y), max(py, zero_y)
                draw.rectangle([x0, top_y, x1, max(top_y + 2, bot_y)], fill=_PALETTE_RGB[idx % len(_PALETTE_RGB)])
                draw.text((x0, plot_bottom + 10), _pdf_safe_text(label)[:10], fill=(71, 85, 105))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _DataPilotPDF(FPDF):
    """Styled PDF layout with consistent header and page-numbered footer."""

    def __init__(self, report_title: str, dataset_name: str, generated_label: str) -> None:
        super().__init__()
        self._report_title = _pdf_safe_text(report_title)
        self._dataset_name = _pdf_safe_text(dataset_name)
        self._generated_label = _pdf_safe_text(generated_label)
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        if self.page_no() == 1:
            self.set_fill_color(15, 41, 66)
            self.rect(0, 0, 210, 28, style="F")
            self.set_xy(12, 6)
            self.set_text_color(255, 255, 255)
            self.set_font("Helvetica", "B", 15)
            self.cell(0, 7, self._report_title, new_x="LMARGIN", new_y="NEXT")
            self.set_x(12)
            self.set_font("Helvetica", "", 9.5)
            self.cell(
                0,
                6,
                f"Dataset: {self._dataset_name}   |   Generated: {self._generated_label}",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            self.set_text_color(30, 41, 59)
            self.set_y(33)
        else:
            self.set_font("Helvetica", "I", 8.5)
            self.set_text_color(100, 116, 139)
            self.cell(0, 6, f"{self._report_title} - {self._dataset_name}", new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(30, 41, 59)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"DataPilot AI Analytics Report  |  Page {self.page_no()}/{{nb}}", align="C")


def _normalize_insights(insights: dict[str, Any] | None) -> dict[str, Any] | None:
    if not insights:
        return None
    if "insights" in insights and isinstance(insights["insights"], dict):
        return insights["insights"]
    return insights


def _add_section_heading(pdf: FPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 41, 66)
    pdf.cell(0, 7, _pdf_safe_text(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(203, 213, 225)
    y = pdf.get_y()
    pdf.line(10, y, 200, y)
    pdf.ln(3)
    pdf.set_text_color(30, 41, 59)


def generate_pdf_report(
    payload: GeneratePDFReportRequest,
    reports_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Build a downloadable PDF business report with KPIs, chart, summary, and results table."""
    target_dir = _reports_root(reports_dir, settings)
    now_utc = datetime.now(UTC)
    generated_label = now_utc.strftime("%Y-%m-%d %H:%M UTC")
    filename = _build_report_filename(payload.dataset_name, ".pdf")
    file_path = target_dir / filename

    cols = payload.columns or (list(payload.rows[0].keys()) if payload.rows else [])
    kpis = _extract_kpis(payload.rows, cols, payload.column_summaries, payload.kpi_cards)

    chart_info = payload.chart
    if chart_info is None and payload.rows:
        chart_info = generate_chart(
            rows=payload.rows,
            columns=cols,
            chart_type="auto",
            question=payload.question,
        )
    chart_png = _render_chart_png_bytes(chart_info, payload.rows) if chart_info else None

    pdf = _DataPilotPDF(
        report_title=payload.report_title,
        dataset_name=payload.dataset_name,
        generated_label=generated_label,
    )
    pdf.alias_nb_pages()
    pdf.add_page()

    # 1. Business Question
    _add_section_heading(pdf, "1. Analysis Scope")
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(28, 6, "Question:")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, _pdf_safe_text(payload.question))

    # 2. Key Performance Indicators
    if kpis:
        _add_section_heading(pdf, "2. Key Performance Indicators")
        card_w = (190 - (len(kpis) - 1) * 4) / len(kpis)
        start_y = pdf.get_y()
        for idx, card in enumerate(kpis):
            x = 10 + idx * (card_w + 4)
            pdf.set_fill_color(241, 245, 249)
            pdf.set_draw_color(203, 213, 225)
            pdf.rect(x, start_y, card_w, 18, style="DF")
            pdf.set_xy(x + 3, start_y + 2.5)
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(71, 85, 105)
            pdf.cell(card_w - 6, 4.5, _pdf_safe_text(card["label"])[:26], new_x="LEFT", new_y="NEXT")
            pdf.set_x(x + 3)
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(15, 41, 66)
            pdf.cell(card_w - 6, 7, _pdf_safe_text(card["value"])[:22])
        pdf.set_y(start_y + 21)
        pdf.set_text_color(30, 41, 59)

    # 3. Business Summary & Insights
    insights_body = _normalize_insights(payload.insights)
    _add_section_heading(pdf, "3. Business Summary & Insights")
    if insights_body:
        explanation = insights_body.get("simple_explanation")
        if explanation:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5.5, _pdf_safe_text(explanation))
            pdf.ln(2)

        for label, key in [
            ("Key Observations", "observations"),
            ("Trends", "trends"),
            ("Opportunities", "opportunities"),
            ("Recommendations", "recommendations"),
            ("Assumptions & Caveats", "assumptions_and_caveats"),
        ]:
            items = insights_body.get(key) or []
            if items:
                pdf.set_font("Helvetica", "B", 9.5)
                pdf.cell(0, 5.5, _pdf_safe_text(label), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 9.5)
                for bullet in items[:5]:
                    pdf.multi_cell(0, 5, _pdf_safe_text(f"  * {bullet}"))
                pdf.ln(1)
    else:
        pdf.set_font("Helvetica", "", 10)
        summary_line = (
            f"Query returned {len(payload.rows):,} row(s) across {len(cols)} column(s) "
            f"from dataset '{payload.dataset_name}'."
        )
        pdf.multi_cell(0, 5.5, _pdf_safe_text(summary_line))

    # 4. Visualization
    if chart_png is not None:
        if pdf.get_y() > 175:
            pdf.add_page()
        _add_section_heading(pdf, "4. Visual Analysis")
        pdf.image(io.BytesIO(chart_png), x=12, w=186)
        pdf.ln(3)

    # 5. Validated SQL & Data Preview
    if payload.validated_sql:
        _add_section_heading(pdf, "5. Validated SQL Query")
        pdf.set_fill_color(248, 250, 252)
        pdf.set_font("Courier", "", 8.5)
        pdf.multi_cell(0, 4.8, _pdf_safe_text(payload.validated_sql), border=1, fill=True)
        pdf.ln(2)

    if cols:
        _add_section_heading(pdf, "6. Query Results Preview")
        preview_rows = payload.rows[:25]
        if not preview_rows:
            pdf.set_font("Helvetica", "I", 9.5)
            pdf.cell(0, 6, "No matching rows returned.", new_x="LMARGIN", new_y="NEXT")
        else:
            display_cols = cols[:6]
            col_w = 190 / len(display_cols)
            pdf.set_fill_color(15, 41, 66)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 8.5)
            for col in display_cols:
                pdf.cell(col_w, 6.5, _pdf_safe_text(col)[:22], border=1, fill=True)
            pdf.ln()

            pdf.set_text_color(30, 41, 59)
            pdf.set_font("Helvetica", "", 8.5)
            for idx, row in enumerate(preview_rows):
                fill = idx % 2 == 1
                pdf.set_fill_color(248, 250, 252)
                for col in display_cols:
                    val_str = _pdf_safe_text(row.get(col, ""))[:24]
                    pdf.cell(col_w, 6, val_str, border=1, fill=fill)
                pdf.ln()

            if len(payload.rows) > len(preview_rows) or len(cols) > len(display_cols):
                pdf.set_font("Helvetica", "I", 8)
                pdf.cell(
                    0,
                    5,
                    f"Showing {len(preview_rows)} of {len(payload.rows)} rows and {len(display_cols)} of {len(cols)} columns. Export CSV for full results.",
                    new_x="LMARGIN",
                    new_y="NEXT",
                )

    pdf.output(str(file_path))

    return {
        "filename": filename,
        "format": "pdf",
        "dataset_name": payload.dataset_name,
        "generated_at": now_utc.isoformat(),
        "row_count": len(payload.rows),
        "kpi_count": len(kpis),
        "has_chart": chart_png is not None,
        "file_size_bytes": int(file_path.stat().st_size),
        "download_url": f"/api/v1/reports/{filename}/download",
    }


def list_generated_reports(
    reports_dir: Path | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """List generated CSV and PDF reports in the reports directory (newest first)."""
    target_dir = _reports_root(reports_dir, settings)
    items: list[dict[str, Any]] = []
    for path in target_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in _ALLOWED_REPORT_EXTENSIONS:
            continue
        stat = path.stat()
        items.append(
            {
                "filename": path.name,
                "format": path.suffix.lower().lstrip("."),
                "file_size_bytes": int(stat.st_size),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                "download_url": f"/api/v1/reports/{path.name}/download",
            }
        )
    items.sort(key=lambda item: item["modified_at"], reverse=True)
    return items


def get_report_file_path(
    filename: str,
    reports_dir: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Resolve and validate a report file path safely inside the reports directory."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ReportNotFoundError("Invalid report filename.")

    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_REPORT_EXTENSIONS:
        raise ReportNotFoundError("Unsupported report format.")

    target_dir = _reports_root(reports_dir, settings).resolve()
    candidate = (target_dir / filename).resolve()
    if candidate.parent != target_dir or not candidate.exists():
        raise ReportNotFoundError(f"Report '{filename}' was not found.")
    return candidate
