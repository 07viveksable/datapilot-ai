"""FastAPI route definitions.

Phase 1: Health check (`/api/v1/health`).
Phase 2: CSV/Excel upload, preview, automated profiling, and non-destructive cleaning.
Phase 3: MySQL database integration and schema inspection.
Phase 4: Gemini AI business analyst Q&A.
Phase 5: Natural-language-to-SQL generation and SQLGlot safety validation.
Phase 6: Safe read-only SQL query execution and result presentation.
Phase 7: Plotly automated charts and Gemini business insights.
Phase 8: CSV and PDF business report generation.
Phase 9: FastAPI integration and Streamlit multi-page SaaS frontend.
Phase 10: Complete — end-to-end tested and documented.
"""

from typing import Any, Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import Engine

from app import __version__
from app.agents.gemini_agent import (
    AskAnalystRequest,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiServiceError,
    GenerateInsightsRequest,
    ask_business_analyst,
    check_gemini_status,
    generate_business_insights,
)
from app.agents.sql_agent import (
    NLToSQLRequest,
    ValidateSQLRequest,
    build_approved_schema,
    generate_and_validate_sql,
)
from app.database.connection import DatabaseConnectionError, check_database_connection
from app.database.models import LoadDatasetToDbRequest
from app.database.schema_manager import (
    TableExistsError,
    TableNotFoundError,
    get_table_schema,
    list_tables_and_schemas,
    store_dataset_in_database,
)
from app.services.chart_service import (
    ChartGenerationError,
    ChartType,
    GenerateChartRequest,
    generate_chart,
)
from app.services.cleaning_service import (
    CleaningOptions,
    apply_cleaning,
    preview_cleaning,
)
from app.services.file_service import (
    DEFAULT_PREVIEW_ROWS,
    DatasetNotFoundError,
    FileValidationError,
    get_dataset_preview,
    list_uploaded_datasets,
    save_uploaded_dataset,
)
from app.services.profiling_service import profile_dataset
from app.services.query_service import (
    AskAndExecuteRequest,
    ExecuteSQLRequest,
    QueryExecutionError,
    ask_and_execute_query,
    execute_validated_sql,
    get_query_history,
)
from app.services.report_service import (
    ExportCSVRequest,
    GeneratePDFReportRequest,
    ReportGenerationError,
    ReportNotFoundError,
    export_results_to_csv,
    generate_pdf_report,
    get_report_file_path,
    list_generated_reports,
)
from app.utils.config import Settings, get_settings
from app.utils.security import SQLValidationError, validate_and_sanitize_sql

router = APIRouter()


def get_optional_engine() -> Engine | None:
    """Provide an optional injected SQLAlchemy Engine (overridden in unit tests)."""
    return None


def get_optional_gemini_client() -> Any | None:
    """Provide an optional injected Gemini client (overridden in unit tests)."""
    return None


@router.get("/health", tags=["System"])
def health_check() -> dict[str, object]:
    """Return service health and non-sensitive configuration readiness."""
    settings = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "phase": "Phase 10 - Complete",
        "config": settings.safe_summary(),
        "pending_modules": [],
    }


def _load_target_schemas(
    table_name: str | None,
    engine: Engine | None,
    settings: Settings,
    allow_empty_on_db_error: bool = False,
) -> list[dict[str, Any]]:
    """Fetch either one requested table schema or all approved database table schemas."""
    if table_name:
        try:
            return [
                get_table_schema(
                    table_name=table_name,
                    engine=engine,
                    settings=settings,
                )
            ]
        except TableNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except DatabaseConnectionError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    try:
        return list_tables_and_schemas(engine=engine, settings=settings)
    except DatabaseConnectionError as exc:
        if allow_empty_on_db_error:
            return []
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/datasets", tags=["Datasets"])
def list_datasets_endpoint() -> dict[str, object]:
    """List all uploaded datasets and their cleaning/MySQL status."""
    settings = get_settings()
    items = list_uploaded_datasets(settings=settings)
    return {"count": len(items), "datasets": items}


@router.post("/datasets/upload", status_code=status.HTTP_201_CREATED, tags=["Datasets"])
async def upload_dataset(
    file: UploadFile = File(...),
    preview_rows: int = Query(default=DEFAULT_PREVIEW_ROWS, ge=1, le=100),
) -> dict[str, object]:
    """Upload a CSV or XLSX dataset, preserve the original, and return a row preview."""
    settings = get_settings()
    content = await file.read()
    try:
        return save_uploaded_dataset(
            filename=file.filename or "",
            content=content,
            preview_rows=preview_rows,
            settings=settings,
        )
    except FileValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/datasets/{dataset_id}/preview", tags=["Datasets"])
def preview_dataset_endpoint(
    dataset_id: str,
    rows: int = Query(default=DEFAULT_PREVIEW_ROWS, ge=1, le=100),
    version: Literal["original", "cleaned"] = Query(default="original"),
) -> dict[str, object]:
    """Preview the first N rows of either the original or cleaned dataset."""
    settings = get_settings()
    try:
        return get_dataset_preview(
            dataset_id=dataset_id,
            rows=rows,
            version=version,
            settings=settings,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except FileValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/datasets/{dataset_id}/profile", tags=["Profiling & Cleaning"])
def profile_dataset_endpoint(
    dataset_id: str,
    version: Literal["original", "cleaned"] = Query(default="original"),
) -> dict[str, object]:
    """Run automated data quality profiling on the original or cleaned dataset."""
    settings = get_settings()
    try:
        return profile_dataset(
            dataset_id=dataset_id,
            version=version,
            settings=settings,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except FileValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/datasets/{dataset_id}/clean/preview", tags=["Profiling & Cleaning"])
def preview_cleaning_endpoint(
    dataset_id: str,
    options: CleaningOptions | None = None,
) -> dict[str, object]:
    """Preview cleaning operations without modifying or overwriting the original dataset."""
    settings = get_settings()
    try:
        return preview_cleaning(
            dataset_id=dataset_id,
            options=options,
            settings=settings,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post("/datasets/{dataset_id}/clean/apply", tags=["Profiling & Cleaning"])
def apply_cleaning_endpoint(
    dataset_id: str,
    options: CleaningOptions | None = None,
) -> dict[str, object]:
    """Apply cleaning operations to a copy while preserving the original dataset."""
    settings = get_settings()
    try:
        return apply_cleaning(
            dataset_id=dataset_id,
            options=options,
            settings=settings,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get("/database/status", tags=["Database"])
def database_status_endpoint(
    readonly: bool = Query(default=False),
    engine: Engine | None = Depends(get_optional_engine),
) -> dict[str, object]:
    """Test MySQL database connectivity and return non-sensitive connection details."""
    settings = get_settings()
    try:
        return check_database_connection(settings=settings, readonly=readonly, engine=engine)
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post(
    "/database/datasets/{dataset_id}/load",
    status_code=status.HTTP_201_CREATED,
    tags=["Database"],
)
def load_dataset_to_database_endpoint(
    dataset_id: str,
    payload: LoadDatasetToDbRequest | None = None,
    engine: Engine | None = Depends(get_optional_engine),
) -> dict[str, object]:
    """Create a MySQL table automatically and load the cleaned or original dataset."""
    settings = get_settings()
    req = payload or LoadDatasetToDbRequest()
    try:
        return store_dataset_in_database(
            dataset_id=dataset_id,
            version=req.version,
            table_name=req.table_name,
            if_exists=req.if_exists,
            settings=settings,
            engine=engine,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except TableExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/database/tables", tags=["Database"])
def list_database_tables_endpoint(
    include_system_tables: bool = Query(default=False),
    engine: Engine | None = Depends(get_optional_engine),
) -> dict[str, object]:
    """List available dataset tables and their schemas from MySQL."""
    settings = get_settings()
    try:
        tables = list_tables_and_schemas(
            engine=engine,
            include_system_tables=include_system_tables,
            settings=settings,
        )
        return {"table_count": len(tables), "tables": tables}
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/database/tables/{table_name}/schema", tags=["Database"])
def get_table_schema_endpoint(
    table_name: str,
    engine: Engine | None = Depends(get_optional_engine),
) -> dict[str, object]:
    """Inspect columns, SQL types, and row count for a specific table."""
    settings = get_settings()
    try:
        return get_table_schema(
            table_name=table_name,
            engine=engine,
            settings=settings,
        )
    except TableNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/ai/status", tags=["AI Analyst"])
def ai_status_endpoint() -> dict[str, object]:
    """Check Gemini configuration and selected free-tier model without calling the API."""
    settings = get_settings()
    return check_gemini_status(settings=settings)


@router.post("/ai/ask", tags=["AI Analyst"])
def ask_ai_analyst_endpoint(
    payload: AskAnalystRequest,
    engine: Engine | None = Depends(get_optional_engine),
    gemini_client: Any | None = Depends(get_optional_gemini_client),
) -> dict[str, object]:
    """Answer a natural-language business question using database schema context only."""
    settings = get_settings()
    tables = _load_target_schemas(
        table_name=payload.table_name,
        engine=engine,
        settings=settings,
        allow_empty_on_db_error=True,
    )

    try:
        return ask_business_analyst(
            question=payload.question,
            tables=tables,
            summary_context=payload.summary_context,
            settings=settings,
            client=gemini_client,
            use_cache=payload.use_cache,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post("/sql/generate", tags=["SQL & Validation"])
def generate_sql_endpoint(
    payload: NLToSQLRequest,
    engine: Engine | None = Depends(get_optional_engine),
    gemini_client: Any | None = Depends(get_optional_gemini_client),
) -> dict[str, object]:
    """Generate a SQL query from natural language using Gemini and validate it via SQLGlot."""
    settings = get_settings()
    tables = _load_target_schemas(
        table_name=payload.table_name,
        engine=engine,
        settings=settings,
        allow_empty_on_db_error=False,
    )

    try:
        return generate_and_validate_sql(
            question=payload.question,
            tables=tables,
            settings=settings,
            client=gemini_client,
            use_cache=payload.use_cache,
        )
    except (ValueError, SQLValidationError, GeminiConfigurationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post("/sql/validate", tags=["SQL & Validation"])
def validate_sql_endpoint(
    payload: ValidateSQLRequest,
    engine: Engine | None = Depends(get_optional_engine),
) -> dict[str, object]:
    """Validate a SQL query against approved database schemas using SQLGlot."""
    settings = get_settings()
    tables = _load_target_schemas(
        table_name=payload.table_name,
        engine=engine,
        settings=settings,
        allow_empty_on_db_error=False,
    )
    approved_schema = build_approved_schema(tables)

    try:
        return validate_and_sanitize_sql(
            sql=payload.sql,
            approved_schema=approved_schema,
            max_rows=settings.QUERY_ROW_LIMIT,
            dialect="mysql",
        )
    except SQLValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/query/execute", tags=["Query Execution"])
def execute_sql_endpoint(
    payload: ExecuteSQLRequest,
    engine: Engine | None = Depends(get_optional_engine),
) -> dict[str, object]:
    """Validate a SQL query via SQLGlot and execute it safely on a read-only connection."""
    settings = get_settings()
    tables = _load_target_schemas(
        table_name=payload.table_name,
        engine=engine,
        settings=settings,
        allow_empty_on_db_error=False,
    )

    try:
        return execute_validated_sql(
            sql=payload.sql,
            tables=tables,
            settings=settings,
            engine=engine,
        )
    except SQLValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except QueryExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/query/ask", tags=["Query Execution"])
def ask_and_execute_endpoint(
    payload: AskAndExecuteRequest,
    engine: Engine | None = Depends(get_optional_engine),
    gemini_client: Any | None = Depends(get_optional_gemini_client),
) -> dict[str, object]:
    """Convert a business question into validated SQL, execute read-only, and return results."""
    settings = get_settings()
    tables = _load_target_schemas(
        table_name=payload.table_name,
        engine=engine,
        settings=settings,
        allow_empty_on_db_error=False,
    )

    try:
        return ask_and_execute_query(
            question=payload.question,
            tables=tables,
            settings=settings,
            engine=engine,
            client=gemini_client,
            use_cache=payload.use_cache,
        )
    except (ValueError, SQLValidationError, GeminiConfigurationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except QueryExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/query/history", tags=["Query Execution"])
def query_history_endpoint(
    limit: int = Query(default=25, ge=1, le=100),
) -> dict[str, object]:
    """Return recent executed query history for the current session."""
    items = get_query_history(limit=limit)
    return {"count": len(items), "history": items}


class AnalyzeQueryRequest(BaseModel):
    """Full end-to-end analytics request: NL -> SQL -> Validate -> Execute -> Chart + Insights."""

    question: str = Field(..., min_length=2, max_length=1000)
    table_name: str | None = Field(default=None, max_length=64)
    chart_type: ChartType = "auto"
    include_insights: bool = True
    use_cache: bool = True


@router.post("/charts/generate", tags=["Charts & Insights"])
def generate_chart_endpoint(payload: GenerateChartRequest) -> dict[str, object]:
    """Generate an interactive Plotly chart from actual query result rows."""
    try:
        return generate_chart(
            rows=payload.rows,
            columns=payload.columns,
            chart_type=payload.chart_type,
            x_column=payload.x_column,
            y_column=payload.y_column,
            title=payload.title,
            question=payload.question,
        )
    except ChartGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/insights/generate", tags=["Charts & Insights"])
def generate_insights_endpoint(
    payload: GenerateInsightsRequest,
    gemini_client: Any | None = Depends(get_optional_gemini_client),
) -> dict[str, object]:
    """Generate structured business insights grounded in actual query results."""
    settings = get_settings()
    try:
        return generate_business_insights(
            question=payload.question,
            rows=payload.rows,
            columns=payload.columns,
            column_summaries=payload.column_summaries,
            validated_sql=payload.validated_sql,
            settings=settings,
            client=gemini_client,
            use_cache=payload.use_cache,
        )
    except (ValueError, GeminiConfigurationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post("/analytics/analyze", tags=["Charts & Insights"])
def analyze_business_question_endpoint(
    payload: AnalyzeQueryRequest,
    engine: Engine | None = Depends(get_optional_engine),
    gemini_client: Any | None = Depends(get_optional_gemini_client),
) -> dict[str, object]:
    """Run full analytics flow: NL-to-SQL -> SQLGlot -> Read-Only DB -> Plotly Chart -> Insights."""
    settings = get_settings()
    tables = _load_target_schemas(
        table_name=payload.table_name,
        engine=engine,
        settings=settings,
        allow_empty_on_db_error=False,
    )

    try:
        query_result = ask_and_execute_query(
            question=payload.question,
            tables=tables,
            settings=settings,
            engine=engine,
            client=gemini_client,
            use_cache=payload.use_cache,
        )
        chart_result = generate_chart(
            rows=query_result["rows"],
            columns=query_result["columns"],
            chart_type=payload.chart_type,
            question=payload.question,
        )
        insights_result: dict[str, Any] | None = None
        if payload.include_insights:
            insights_result = generate_business_insights(
                question=payload.question,
                rows=query_result["rows"],
                columns=query_result["columns"],
                column_summaries=query_result["column_summaries"],
                validated_sql=query_result["validated_sql"],
                settings=settings,
                client=gemini_client,
                use_cache=payload.use_cache,
            )

        return {
            **query_result,
            "chart": chart_result,
            "insights": insights_result,
        }
    except (ValueError, SQLValidationError, ChartGenerationError, GeminiConfigurationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except QueryExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/reports/csv", status_code=status.HTTP_201_CREATED, tags=["Reports"])
def export_csv_report_endpoint(payload: ExportCSVRequest) -> dict[str, object]:
    """Export query results to a downloadable CSV report."""
    settings = get_settings()
    try:
        return export_results_to_csv(
            dataset_name=payload.dataset_name,
            rows=payload.rows,
            columns=payload.columns,
            settings=settings,
        )
    except ReportGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/reports/pdf", status_code=status.HTTP_201_CREATED, tags=["Reports"])
def generate_pdf_report_endpoint(payload: GeneratePDFReportRequest) -> dict[str, object]:
    """Generate a downloadable PDF business report with KPIs, chart, summary, and table."""
    settings = get_settings()
    try:
        return generate_pdf_report(payload=payload, settings=settings)
    except (ReportGenerationError, ChartGenerationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/reports", tags=["Reports"])
def list_reports_endpoint() -> dict[str, object]:
    """List generated CSV and PDF reports available for download."""
    settings = get_settings()
    items = list_generated_reports(settings=settings)
    return {"count": len(items), "reports": items}


@router.get("/reports/{filename}/download", tags=["Reports"])
def download_report_endpoint(filename: str) -> FileResponse:
    """Download a generated CSV or PDF report by filename."""
    settings = get_settings()
    try:
        file_path = get_report_file_path(filename=filename, settings=settings)
    except ReportNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    media_type = "application/pdf" if file_path.suffix.lower() == ".pdf" else "text/csv"
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=file_path.name,
    )
