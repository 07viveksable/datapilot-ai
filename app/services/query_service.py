"""Safe read-only SQL query execution and result presentation service (Phase 6).

Always validates SQL with SQLGlot before execution, enforces row limits and
timeouts, executes using the configured read-only database user, and formats
results with column summaries for tables, charts, and insights.
"""

from __future__ import annotations

import time
from collections import deque
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import sqlglot
from pydantic import BaseModel, Field
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.agents.sql_agent import build_approved_schema, generate_and_validate_sql
from app.database.connection import format_db_error, get_engine
from app.services.file_service import to_json_safe
from app.utils.config import Settings, get_settings
from app.utils.security import SQLValidationError, validate_and_sanitize_sql

_MAX_HISTORY_ENTRIES = 100
_query_history: deque[dict[str, Any]] = deque(maxlen=_MAX_HISTORY_ENTRIES)


class QueryExecutionError(RuntimeError):
    """Raised when a validated SQL query fails during database execution."""


class ExecuteSQLRequest(BaseModel):
    """Request payload for validating and executing a read-only SQL query."""

    sql: str = Field(..., min_length=1, max_length=5000)
    table_name: str | None = Field(default=None, max_length=64)


class AskAndExecuteRequest(BaseModel):
    """Request payload for NL-to-SQL generation, safety validation, and execution."""

    question: str = Field(..., min_length=2, max_length=1000)
    table_name: str | None = Field(default=None, max_length=64)
    use_cache: bool = True


def get_query_history(limit: int = 25) -> list[dict[str, Any]]:
    """Return recent executed queries for the current session (newest first)."""
    clamped = max(1, min(limit, _MAX_HISTORY_ENTRIES))
    return list(_query_history)[:clamped]


def clear_query_history() -> None:
    """Clear stored session query history."""
    _query_history.clear()


def _record_history(entry: dict[str, Any]) -> None:
    """Prepend a non-sensitive query execution summary to session history."""
    _query_history.appendleft(entry)


def _summarize_columns(columns: list[str], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize returned columns (role, non-null count, and numeric min/max/sum/avg)."""
    if not columns:
        return []

    df = pd.DataFrame(rows, columns=columns)
    summaries: list[dict[str, Any]] = []

    for col in columns:
        series = df[col] if col in df.columns else pd.Series(dtype="object")
        non_null = series.dropna()
        non_null_count = int(len(non_null))

        if non_null_count > 0 and pd.api.types.is_numeric_dtype(non_null) and not pd.api.types.is_bool_dtype(non_null):
            summaries.append(
                {
                    "name": col,
                    "role": "numeric",
                    "non_null_count": non_null_count,
                    "min": round(float(non_null.min()), 4),
                    "max": round(float(non_null.max()), 4),
                    "sum": round(float(non_null.sum()), 4),
                    "avg": round(float(non_null.mean()), 4),
                }
            )
        elif non_null_count > 0 and pd.api.types.is_datetime64_any_dtype(non_null):
            summaries.append(
                {
                    "name": col,
                    "role": "datetime",
                    "non_null_count": non_null_count,
                }
            )
        else:
            summaries.append(
                {
                    "name": col,
                    "role": "categorical",
                    "non_null_count": non_null_count,
                    "unique_count": int(non_null.nunique()) if non_null_count > 0 else 0,
                }
            )

    return summaries


def _transpile_for_engine(validated_sql: str, dialect_name: str) -> str:
    """Adapt validated MySQL SQL only when executing against a non-MySQL engine (e.g. test SQLite)."""
    if dialect_name == "mysql":
        return validated_sql
    return sqlglot.transpile(validated_sql, read="mysql", write=dialect_name)[0]


def execute_validated_sql(
    sql: str,
    tables: list[dict[str, Any]],
    settings: Settings | None = None,
    engine: Engine | None = None,
    question: str | None = None,
) -> dict[str, Any]:
    """Validate SQL via SQLGlot, execute safely on a read-only connection, and format results."""
    approved_schema = build_approved_schema(tables)
    if not approved_schema:
        raise SQLValidationError(
            "No approved dataset tables are loaded in the database yet."
        )

    cfg = settings or get_settings()
    validation = validate_and_sanitize_sql(
        sql=sql,
        approved_schema=approved_schema,
        max_rows=cfg.QUERY_ROW_LIMIT,
        dialect="mysql",
    )
    validated_sql = validation["validated_sql"]
    applied_limit = int(validation["applied_limit"])

    using_readonly = bool(cfg.DB_READONLY_USER.strip())
    owns_engine = engine is None
    db_engine = engine or get_engine(cfg, readonly=True)

    started = time.perf_counter()
    try:
        exec_sql = _transpile_for_engine(validated_sql, db_engine.dialect.name)
        with db_engine.connect() as conn:
            if db_engine.dialect.name == "mysql":
                timeout_ms = cfg.QUERY_TIMEOUT_SECONDS * 1000
                try:
                    conn.execute(text(f"SET SESSION max_execution_time = {int(timeout_ms)}"))
                except SQLAlchemyError:
                    # Older MySQL/MariaDB or restricted permissions still fall back to PyMySQL read_timeout
                    pass

            result = conn.execution_options(timeout=cfg.QUERY_TIMEOUT_SECONDS).execute(
                text(exec_sql)
            )
            columns = [str(col) for col in result.keys()]
            fetched_rows = result.fetchmany(applied_limit + 1)
    except SQLAlchemyError as exc:
        raise QueryExecutionError(format_db_error(exc, cfg)) from exc
    finally:
        if owns_engine:
            db_engine.dispose()

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    truncated = len(fetched_rows) > applied_limit
    sliced_rows = fetched_rows[:applied_limit]

    formatted_rows: list[dict[str, Any]] = [
        {
            col: to_json_safe(row[idx])
            for idx, col in enumerate(columns)
        }
        for row in sliced_rows
    ]

    column_summaries = _summarize_columns(columns, formatted_rows)
    payload: dict[str, Any] = {
        "validated_sql": validated_sql,
        "tables_used": validation["tables_used"],
        "columns": columns,
        "column_summaries": column_summaries,
        "rows": formatted_rows,
        "row_count": len(formatted_rows),
        "applied_limit": applied_limit,
        "limit_enforced": validation["limit_enforced"],
        "at_row_limit": len(formatted_rows) == applied_limit,
        "truncated": truncated,
        "execution_time_ms": elapsed_ms,
        "using_readonly_account": using_readonly if db_engine.dialect.name == "mysql" else False,
    }

    _record_history(
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "question": question,
            "validated_sql": validated_sql,
            "tables_used": validation["tables_used"],
            "row_count": len(formatted_rows),
            "execution_time_ms": elapsed_ms,
        }
    )

    return payload


def ask_and_execute_query(
    question: str,
    tables: list[dict[str, Any]],
    settings: Settings | None = None,
    engine: Engine | None = None,
    client: Any | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Full NL-to-SQL pipeline: generate SQL with Gemini, validate with SQLGlot, and execute safely."""
    cfg = settings or get_settings()
    sql_result = generate_and_validate_sql(
        question=question,
        tables=tables,
        settings=cfg,
        client=client,
        use_cache=use_cache,
    )

    exec_result = execute_validated_sql(
        sql=sql_result["validated_sql"],
        tables=tables,
        settings=cfg,
        engine=engine,
        question=sql_result["question"],
    )

    return {
        "question": sql_result["question"],
        "generated_sql": sql_result["generated_sql"],
        "model": sql_result["model"],
        "cached": sql_result["cached"],
        "usage": sql_result["usage"],
        **exec_result,
    }
