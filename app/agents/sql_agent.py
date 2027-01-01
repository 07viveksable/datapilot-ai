"""Natural-language-to-SQL generation and SQLGlot safety validation agent (Phase 5).

Workflow:
1. Receive a user's business question and approved database schema.
2. Ask Gemini to generate a single MySQL read-only SELECT query.
3. Strip any markdown fences and parse/validate with SQLGlot AST checks.
4. Enforce approved tables/columns and sensible row limits before returning.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from app.agents.gemini_agent import (
    GeminiServiceError,
    QuestionCache,
    create_gemini_client,
    extract_usage,
    format_schema_context,
    translate_gemini_error,
)
from app.utils.config import Settings, get_settings
from app.utils.security import SQLValidationError, validate_and_sanitize_sql

_SQL_SYSTEM_INSTRUCTION = """You are a senior MySQL Data Analyst SQL generator for DataPilot AI.

Convert the user's natural-language business question into a single valid MySQL SELECT query using ONLY the tables and columns shown in the schema.

Strict Rules:
1. Output ONLY raw SQL (no markdown fences, no commentary, no explanations).
2. Generate exactly ONE read-only SELECT statement (never INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, SHOW, USE, or SET).
3. Use ONLY table names and column names that exist in the provided schema.
4. Include a sensible LIMIT clause when returning detail rows (e.g., LIMIT 100 or LIMIT 10 for top-N requests).
5. Use clear, readable column aliases (e.g., AS total_revenue) for aggregations."""

_CODE_FENCE_PATTERN = re.compile(
    r"```(?:sql|mysql)?\s*(.*?)```",
    re.IGNORECASE | re.DOTALL,
)

_sql_cache = QuestionCache()


class NLToSQLRequest(BaseModel):
    """Request payload for generating and validating SQL from a business question."""

    question: str = Field(..., min_length=2, max_length=1000)
    table_name: str | None = Field(default=None, max_length=64)
    use_cache: bool = True


class ValidateSQLRequest(BaseModel):
    """Request payload for validating a user-supplied SQL query with SQLGlot."""

    sql: str = Field(..., min_length=1, max_length=5000)
    table_name: str | None = Field(default=None, max_length=64)


def clear_sql_cache() -> None:
    """Clear cached NL-to-SQL responses."""
    _sql_cache.clear()


def build_approved_schema(tables: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Build `{table_name: {col_names}}` lookup dictionary from inspected database schemas."""
    approved: dict[str, set[str]] = {}
    for table in tables:
        tbl_name = str(table.get("table_name", "")).strip().lower()
        if not tbl_name:
            continue
        cols = {
            str(col.get("name", "")).strip().lower()
            for col in table.get("columns", [])
            if col.get("name")
        }
        approved[tbl_name] = cols
    return approved


def strip_sql_markdown(raw_text: str) -> str:
    """Extract raw SQL text if Gemini wrapped it in markdown fences or labels."""
    text = (raw_text or "").strip()
    match = _CODE_FENCE_PATTERN.search(text)
    if match:
        text = match.group(1).strip()
    if text.lower().startswith("sql:"):
        text = text[4:].strip()
    return text


def _build_sql_cache_key(model: str, schema_text: str, question: str, max_rows: int) -> str:
    normalized_q = " ".join(question.strip().lower().split())
    payload = f"sql|{model}|{max_rows}\n{schema_text}\n{normalized_q}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generate_and_validate_sql(
    question: str,
    tables: list[dict[str, Any]],
    settings: Settings | None = None,
    client: Any | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate SQL from a business question using Gemini and validate it via SQLGlot."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Please enter a business question.")

    approved_schema = build_approved_schema(tables)
    if not approved_schema:
        raise SQLValidationError(
            "No approved dataset tables are loaded in the database yet. "
            "Upload and load a dataset into MySQL first."
        )

    cfg = settings or get_settings()
    schema_context = format_schema_context(tables)
    cache_key = _build_sql_cache_key(
        cfg.GEMINI_MODEL,
        schema_context,
        cleaned_question,
        cfg.QUERY_ROW_LIMIT,
    )

    if use_cache:
        cached_result = _sql_cache.get(cache_key)
        if cached_result is not None:
            cached_result["cached"] = True
            return cached_result

    active_client = client if client is not None else create_gemini_client(cfg)
    prompt = (
        f"{schema_context}\n\n"
        f"Business Question: {cleaned_question}\n\n"
        "Return ONLY the MySQL SELECT query."
    )

    try:
        response = active_client.models.generate_content(
            model=cfg.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SQL_SYSTEM_INSTRUCTION,
                temperature=0.0,
                max_output_tokens=512,
            ),
        )
    except (genai_errors.APIError, Exception) as exc:
        raise translate_gemini_error(exc, cfg) from exc

    raw_sql = strip_sql_markdown(getattr(response, "text", None) or "")
    if not raw_sql:
        raise GeminiServiceError("Gemini returned an empty SQL response.")

    # Never skip SQLGlot validation on AI-generated SQL
    validation = validate_and_sanitize_sql(
        sql=raw_sql,
        approved_schema=approved_schema,
        max_rows=cfg.QUERY_ROW_LIMIT,
        dialect="mysql",
    )

    result: dict[str, Any] = {
        "question": cleaned_question,
        "generated_sql": raw_sql,
        "validated_sql": validation["validated_sql"],
        "is_valid": validation["is_valid"],
        "tables_used": validation["tables_used"],
        "applied_limit": validation["applied_limit"],
        "limit_enforced": validation["limit_enforced"],
        "model": cfg.GEMINI_MODEL,
        "cached": False,
        "usage": extract_usage(response),
    }

    if use_cache:
        _sql_cache.set(cache_key, result)

    return result
