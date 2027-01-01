"""Google Gemini AI business analyst agent (Phase 4).

Uses the official `google-genai` SDK directly with configurable free-tier
Flash models (`GEMINI_MODEL`), schema-only context (never full raw datasets),
response caching to save quota, and secret-safe error handling.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from app.utils.config import Settings, get_settings
from app.utils.security import redact_secrets

_MAX_CACHE_ENTRIES = 128
_CACHE_TTL_SECONDS = 1800
_MAX_SUMMARY_CHARS = 4000
_MAX_INSIGHT_SAMPLE_ROWS = 25

_INSIGHTS_SYSTEM_INSTRUCTION = """You are DataPilot AI, a senior Business Data Analyst interpreting real SQL query results.

Rules you must follow:
1. Base every number, ranking, and observation strictly on the provided query result rows and column summaries. Never invent figures.
2. Clearly distinguish confirmed observations (what the numbers directly show) from assumptions or hypotheses.
3. Never claim that a correlation proves causation.
4. Keep the explanation simple, actionable, and grounded in the actual returned data.
5. Return valid JSON matching the requested schema."""

_ANALYST_SYSTEM_INSTRUCTION = """You are DataPilot AI, a careful and practical Business Data Analyst.

Rules you must follow:
1. Base your answer strictly on the provided database schema (tables, columns, types, row counts) and any summarized context.
2. Never invent, estimate, or fabricate business numbers, totals, rankings, or query results that were not provided to you.
3. If answering the user's question accurately requires running a SQL query against the actual rows, clearly state which table(s) and column(s) would be queried and explain the analytical logic in plain business language.
4. Clearly distinguish confirmed observations from assumptions, and never claim correlation proves causation.
5. Keep explanations concise, structured, and easy for a business stakeholder to understand."""


class GeminiConfigurationError(RuntimeError):
    """Raised when GEMINI_API_KEY / GEMINI_MODEL is missing, placeholder, or invalid."""


class GeminiRateLimitError(RuntimeError):
    """Raised when Gemini API free-tier rate limits or quota are exceeded."""


class GeminiServiceError(RuntimeError):
    """Raised when the Gemini API request fails or returns an empty response."""


class AskAnalystRequest(BaseModel):
    """Request payload for asking the Gemini Business Analyst a question."""

    question: str = Field(..., min_length=2, max_length=1000)
    table_name: str | None = Field(default=None, max_length=64)
    summary_context: str | None = Field(default=None, max_length=_MAX_SUMMARY_CHARS)
    use_cache: bool = True


class BusinessInsightsModel(BaseModel):
    """Structured business insights grounded in actual SQL query results."""

    simple_explanation: str
    observations: list[str]
    trends: list[str]
    opportunities: list[str]
    recommendations: list[str]
    assumptions_and_caveats: list[str]


class GenerateInsightsRequest(BaseModel):
    """Request payload for generating business insights from query results."""

    question: str = Field(..., min_length=2, max_length=1000)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    column_summaries: list[dict[str, Any]] = Field(default_factory=list)
    validated_sql: str | None = Field(default=None, max_length=5000)
    use_cache: bool = True


class QuestionCache:
    """Bounded in-memory TTL cache to avoid duplicate Gemini calls for identical prompts."""

    def __init__(self, max_entries: int = _MAX_CACHE_ENTRIES, ttl_seconds: int = _CACHE_TTL_SECONDS) -> None:
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return dict(value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (time.monotonic() + self._ttl_seconds, dict(value))
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


_response_cache = QuestionCache()


def clear_response_cache() -> None:
    """Clear cached Gemini responses (useful in tests or after schema updates)."""
    _response_cache.clear()


def check_gemini_status(settings: Settings | None = None) -> dict[str, Any]:
    """Return non-sensitive Gemini readiness without making a quota-consuming API call."""
    cfg = settings or get_settings()
    configured = cfg.is_gemini_configured()
    return {
        "configured": configured,
        "model": cfg.GEMINI_MODEL,
        "free_tier_mode": True,
        "message": (
            f"Gemini is configured to use model '{cfg.GEMINI_MODEL}'."
            if configured
            else "GEMINI_API_KEY is not configured yet. Add your key in .env to enable AI analysis."
        ),
    }


def create_gemini_client(settings: Settings | None = None) -> genai.Client:
    """Create an official Google GenAI SDK client using GEMINI_API_KEY from settings."""
    cfg = settings or get_settings()
    if not cfg.is_gemini_configured():
        raise GeminiConfigurationError(
            "GEMINI_API_KEY is missing or still set to a placeholder in .env. "
            "Add a valid Google Gemini API key to continue."
        )
    return genai.Client(api_key=cfg.GEMINI_API_KEY.get_secret_value())


def format_schema_context(
    tables: list[dict[str, Any]],
    summary_context: str | None = None,
) -> str:
    """Format table schemas and optional summarized stats into a compact prompt block."""
    lines: list[str] = []

    if tables:
        lines.append("Available Database Tables & Schemas:")
        for table in tables:
            tbl_name = table.get("table_name", "unknown")
            row_count = table.get("row_count", "unknown")
            lines.append(f"- Table `{tbl_name}` ({row_count} rows):")
            for col in table.get("columns", []):
                col_name = col.get("name", "unknown")
                col_type = col.get("type", "unknown")
                nullable = "NULL" if col.get("nullable", True) else "NOT NULL"
                lines.append(f"    - {col_name}: {col_type} ({nullable})")
    else:
        lines.append("Available Database Tables & Schemas: None loaded yet.")

    if summary_context and summary_context.strip():
        trimmed = summary_context.strip()[:_MAX_SUMMARY_CHARS]
        lines.append("")
        lines.append("Additional Summarized Context:")
        lines.append(trimmed)

    return "\n".join(lines)


def _secret_values(settings: Settings) -> list[str]:
    """Collect secrets that must never appear in logs or user-facing errors."""
    return [
        settings.GEMINI_API_KEY.get_secret_value(),
        settings.DB_PASSWORD.get_secret_value(),
        settings.DB_READONLY_PASSWORD.get_secret_value(),
    ]


def translate_gemini_error(exc: Exception, settings: Settings) -> RuntimeError:
    """Convert raw SDK exceptions into clear, secret-redacted DataPilot errors."""
    raw = redact_secrets(str(exc), _secret_values(settings))
    lowered = raw.lower()
    status_code = getattr(exc, "code", None)

    if (
        status_code == 429
        or "429" in lowered
        or "resource_exhausted" in lowered
        or "quota" in lowered
        or "rate limit" in lowered
    ):
        return GeminiRateLimitError(
            "Gemini API free-tier rate limit or quota reached. "
            "Wait a moment and retry, or check your Gemini API quota usage."
        )

    if (
        status_code in (401, 403)
        or "api key not valid" in lowered
        or "api_key_invalid" in lowered
        or "permission_denied" in lowered
        or "unauthorized" in lowered
    ):
        return GeminiConfigurationError(
            "Gemini API authentication failed. Verify GEMINI_API_KEY in your .env file."
        )

    if status_code == 404 or "not found" in lowered:
        return GeminiServiceError(
            f"Configured Gemini model '{settings.GEMINI_MODEL}' was not found or is unavailable. "
            "Check GEMINI_MODEL in your .env file."
        )

    return GeminiServiceError(f"Gemini API request failed: {raw}")


def _build_cache_key(model: str, schema_context: str, question: str) -> str:
    """Build a deterministic hash key for caching identical schema + question requests."""
    normalized_q = " ".join(question.strip().lower().split())
    payload = f"{model}\n---\n{schema_context}\n---\n{normalized_q}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_usage(response: Any) -> dict[str, int] | None:
    """Safely extract token usage counts from a GenAI response if present."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)
    if prompt_tokens is None and output_tokens is None and total_tokens is None:
        return None
    return {
        "prompt_tokens": int(prompt_tokens or 0),
        "output_tokens": int(output_tokens or 0),
        "total_tokens": int(total_tokens or 0),
    }


def ask_business_analyst(
    question: str,
    tables: list[dict[str, Any]] | None = None,
    summary_context: str | None = None,
    settings: Settings | None = None,
    client: Any | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Answer a natural-language business question using database schema and context only."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Please enter a business question.")

    cfg = settings or get_settings()
    table_list = tables or []
    schema_context = format_schema_context(table_list, summary_context=summary_context)
    table_names = [str(t.get("table_name")) for t in table_list if t.get("table_name")]

    cache_key = _build_cache_key(cfg.GEMINI_MODEL, schema_context, cleaned_question)
    if use_cache:
        cached_result = _response_cache.get(cache_key)
        if cached_result is not None:
            cached_result["cached"] = True
            return cached_result

    active_client = client if client is not None else create_gemini_client(cfg)
    prompt = (
        f"{schema_context}\n\n"
        f"User Question: {cleaned_question}\n\n"
        "Provide a clear business-analyst response grounded strictly in the schema and context above."
    )

    try:
        response = active_client.models.generate_content(
            model=cfg.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_ANALYST_SYSTEM_INSTRUCTION,
                temperature=0.2,
                max_output_tokens=1024,
            ),
        )
    except (genai_errors.APIError, Exception) as exc:
        raise translate_gemini_error(exc, cfg) from exc

    answer_text = (getattr(response, "text", None) or "").strip()
    if not answer_text:
        raise GeminiServiceError("Gemini returned an empty response. Please try rephrasing your question.")

    result: dict[str, Any] = {
        "question": cleaned_question,
        "answer": answer_text,
        "model": cfg.GEMINI_MODEL,
        "cached": False,
        "schema_tables_used": table_names,
        "usage": extract_usage(response),
    }

    if use_cache:
        _response_cache.set(cache_key, result)

    return result


def _parse_insights_payload(raw_text: str) -> BusinessInsightsModel:
    """Parse Gemini JSON text into BusinessInsightsModel, stripping optional markdown fences."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.IGNORECASE | re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed_json = json.loads(cleaned)
        return BusinessInsightsModel.model_validate(parsed_json)
    except Exception as exc:
        raise GeminiServiceError(
            f"Could not parse structured business insights from Gemini response: {exc}"
        ) from exc


def generate_business_insights(
    question: str,
    rows: list[dict[str, Any]],
    columns: list[str] | None = None,
    column_summaries: list[dict[str, Any]] | None = None,
    validated_sql: str | None = None,
    settings: Settings | None = None,
    client: Any | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate structured business insights from actual SQL query results via Gemini."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Please enter a business question.")

    cfg = settings or get_settings()
    if not rows:
        return {
            "question": cleaned_question,
            "model": cfg.GEMINI_MODEL,
            "cached": False,
            "rows_analyzed": 0,
            "insights": {
                "simple_explanation": "The query returned 0 matching rows, so no metrics or trends could be calculated from this result set.",
                "observations": ["No records matched the executed query criteria."],
                "trends": ["No trends can be observed from an empty result set."],
                "opportunities": ["Verify whether filters, date ranges, or category names in the query match values in the table."],
                "recommendations": ["Broaden the query filters or inspect sample rows using the SQL Explorer or Data Preview."],
                "assumptions_and_caveats": ["An empty result does not necessarily mean zero business activity; it reflects the exact filters applied."],
            },
            "usage": None,
        }

    sample_rows = rows[:_MAX_INSIGHT_SAMPLE_ROWS]
    summaries_payload = column_summaries or []
    result_digest_source = json.dumps(
        {
            "q": " ".join(cleaned_question.lower().split()),
            "sql": (validated_sql or "").strip(),
            "cols": columns or list(rows[0].keys()),
            "summaries": summaries_payload,
            "sample": sample_rows,
            "total_rows": len(rows),
        },
        sort_keys=True,
        default=str,
    )
    cache_key = hashlib.sha256(f"insights|{cfg.GEMINI_MODEL}|{result_digest_source}".encode("utf-8")).hexdigest()

    if use_cache:
        cached = _response_cache.get(cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

    active_client = client if client is not None else create_gemini_client(cfg)
    prompt = (
        f"Business Question: {cleaned_question}\n"
        f"Executed SQL: {validated_sql or 'Not provided'}\n"
        f"Total Returned Rows: {len(rows)} (showing up to {len(sample_rows)} sample rows)\n"
        f"Columns: {columns or list(rows[0].keys())}\n"
        f"Column Summaries: {json.dumps(summaries_payload, default=str)}\n"
        f"Sample Query Results: {json.dumps(sample_rows, default=str)}\n\n"
        "Provide:\n"
        "- simple_explanation: plain-English summary of what the results show\n"
        "- observations: concrete facts observed directly in the numbers\n"
        "- trends: patterns or comparisons visible in the results\n"
        "- opportunities: potential business opportunities suggested by the data\n"
        "- recommendations: practical actions supported by the results\n"
        "- assumptions_and_caveats: clearly separate assumptions from observations and note that correlation does not prove causation"
    )

    try:
        response = active_client.models.generate_content(
            model=cfg.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_INSIGHTS_SYSTEM_INSTRUCTION,
                temperature=0.2,
                max_output_tokens=1024,
                response_mime_type="application/json",
                response_schema=BusinessInsightsModel,
            ),
        )
    except (genai_errors.APIError, Exception) as exc:
        raise translate_gemini_error(exc, cfg) from exc

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise GeminiServiceError("Gemini returned an empty business insights response.")

    insights_model = _parse_insights_payload(raw_text)
    result: dict[str, Any] = {
        "question": cleaned_question,
        "model": cfg.GEMINI_MODEL,
        "cached": False,
        "rows_analyzed": len(sample_rows),
        "total_rows": len(rows),
        "insights": insights_model.model_dump(),
        "usage": extract_usage(response),
    }

    if use_cache:
        _response_cache.set(cache_key, result)

    return result
