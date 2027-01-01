"""Security helpers for secret redaction, upload path safety, and SQLGlot guardrails.

Phase 1: Secret redaction for logs and error messages.
Phase 2: Filename and dataset ID sanitization to prevent path traversal.
Phase 3: SQL table identifier sanitization.
Phase 5: SQLGlot AST parsing and strict read-only SELECT validation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

_DATASET_ID_PATTERN = re.compile(r"^ds_[a-f0-9]{12}$")
_MYSQL_MAX_IDENTIFIER_LEN = 64

_FORBIDDEN_EXPRESSION_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Merge,
    exp.Set,
    exp.Commit,
    exp.Rollback,
    exp.Transaction,
    exp.Lock,
    exp.LoadData,
    exp.Into,
    exp.Copy,
    exp.Pragma,
    exp.TruncateTable,
    exp.Grant,
    exp.Revoke,
)

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "sleep",
        "benchmark",
        "load_file",
        "get_lock",
        "release_lock",
        "is_free_lock",
        "is_used_lock",
        "sys_exec",
        "sys_eval",
    }
)


class SQLValidationError(ValueError):
    """Raised when a SQL query fails syntax, read-only, schema, or safety checks."""


def redact_secrets(message: str, secrets: Iterable[str] | None = None) -> str:
    """Replace any known secret strings in `message` with `[REDACTED]`."""
    if not message or not secrets:
        return message

    sanitized = message
    for secret in secrets:
        cleaned = secret.strip()
        if cleaned:
            sanitized = sanitized.replace(cleaned, "[REDACTED]")
    return sanitized


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base_name = Path(filename.strip()).name
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    return sanitized.strip("._") or "dataset"


def sanitize_table_name(name: str, max_length: int = _MYSQL_MAX_IDENTIFIER_LEN) -> str:
    """Convert a dataset or file name into a safe lowercase SQL table identifier."""
    stem = Path(name.strip()).stem if "." in name else name.strip()
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", stem).lower().strip("_")
    if not cleaned:
        cleaned = "dataset_table"
    if cleaned[0].isdigit():
        cleaned = f"tbl_{cleaned}"
    return cleaned[:max_length].rstrip("_") or "dataset_table"


def validate_dataset_id(dataset_id: str) -> str:
    """Ensure a dataset identifier matches the expected safe format."""
    cleaned = dataset_id.strip()
    if not _DATASET_ID_PATTERN.match(cleaned):
        raise ValueError("Invalid dataset identifier format.")
    return cleaned


def _collect_cte_columns(tree: exp.Expression) -> set[str]:
    """Collect column names and aliases exposed by CTE definitions."""
    cte_cols: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        for alias_col in cte.args.get("alias").columns if cte.args.get("alias") else []:
            cte_cols.add(alias_col.name.lower())
        query = cte.this
        if isinstance(query, exp.Query):
            for proj in query.expressions:
                if isinstance(proj, exp.Alias) and proj.alias:
                    cte_cols.add(proj.alias.lower())
                elif isinstance(proj, exp.Column) and proj.name:
                    cte_cols.add(proj.name.lower())
    return cte_cols


def validate_and_sanitize_sql(
    sql: str,
    approved_schema: dict[str, set[str]],
    max_rows: int = 500,
    dialect: str = "mysql",
) -> dict[str, Any]:
    """Parse SQL with SQLGlot and enforce strict read-only SELECT, table/column, and row-limit rules."""
    cleaned_sql = (sql or "").strip()
    if not cleaned_sql:
        raise SQLValidationError("SQL query is empty.")

    if not approved_schema:
        raise SQLValidationError(
            "No approved dataset tables are available in the database to query."
        )

    normalized_schema = {
        tbl.lower(): {col.lower() for col in cols}
        for tbl, cols in approved_schema.items()
    }

    try:
        parsed_statements = sqlglot.parse(cleaned_sql, read=dialect)
    except ParseError as exc:
        raise SQLValidationError(f"Invalid SQL syntax: {exc}") from exc

    non_empty = [stmt for stmt in parsed_statements if stmt is not None]
    if len(non_empty) == 0:
        raise SQLValidationError("SQL query is empty.")
    if len(non_empty) > 1:
        raise SQLValidationError(
            "Multiple SQL statements are not allowed. Submit a single SELECT query."
        )

    tree = non_empty[0]

    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLValidationError(
            f"Only read-only SELECT queries are permitted (detected '{type(tree).__name__}')."
        )

    # Walk the entire AST to reject write/DDL/admin nodes and dangerous functions
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_EXPRESSION_TYPES):
            raise SQLValidationError(
                f"Forbidden SQL operation '{type(node).__name__}' is not allowed."
            )
        if isinstance(node, exp.Func):
            func_candidates = {
                (node.name or "").lower(),
                (node.sql_name() or "").lower(),
            }
            blocked = func_candidates & _FORBIDDEN_FUNCTIONS
            if blocked:
                func_label = next(iter(blocked))
                raise SQLValidationError(
                    f"SQL function '{func_label}' is blocked for security reasons."
                )

    cte_names = {
        cte.alias_or_name.lower()
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
    }

    referenced_tables: list[str] = []
    alias_to_table: dict[str, str] = {}

    for tbl in tree.find_all(exp.Table):
        if tbl.db or tbl.catalog:
            raise SQLValidationError(
                "Cross-database or schema-qualified table references are not allowed."
            )
        tbl_name = tbl.name.lower()
        if not tbl_name:
            continue
        if tbl_name in cte_names:
            if tbl.alias:
                alias_to_table[tbl.alias.lower()] = tbl_name
            continue
        if tbl_name not in normalized_schema:
            raise SQLValidationError(
                f"Table '{tbl.name}' is not in the approved dataset tables."
            )
        if tbl_name not in referenced_tables:
            referenced_tables.append(tbl_name)
        if tbl.alias:
            alias_to_table[tbl.alias.lower()] = tbl_name

    if not referenced_tables:
        raise SQLValidationError(
            "Query must reference at least one approved dataset table."
        )

    select_aliases = {
        alias_node.alias.lower()
        for alias_node in tree.find_all(exp.Alias)
        if alias_node.alias
    }
    cte_columns = _collect_cte_columns(tree)
    allowed_unqualified_columns = set().union(
        *[normalized_schema[t] for t in referenced_tables]
    )

    for col in tree.find_all(exp.Column):
        if isinstance(col.this, exp.Star):
            continue
        col_name = col.name.lower()
        if not col_name:
            continue

        qualifier = col.table.lower() if col.table else ""
        if qualifier:
            resolved_table = alias_to_table.get(qualifier, qualifier)
            if resolved_table in cte_names:
                continue
            if resolved_table not in normalized_schema:
                raise SQLValidationError(
                    f"Table alias or reference '{col.table}' is not an approved table."
                )
            if col_name not in normalized_schema[resolved_table]:
                raise SQLValidationError(
                    f"Column '{col.name}' does not exist in table '{resolved_table}'."
                )
        else:
            if (
                col_name not in allowed_unqualified_columns
                and col_name not in select_aliases
                and col_name not in cte_columns
            ):
                raise SQLValidationError(
                    f"Column '{col.name}' is not permitted or does not exist in the approved tables."
                )

    # Enforce sensible row limit on the outermost query
    limit_enforced = False
    applied_limit = max_rows
    existing_limit = tree.args.get("limit")
    if existing_limit is None:
        tree = tree.limit(max_rows)
        limit_enforced = True
    else:
        limit_expr = existing_limit.expression
        parsed_limit: int | None = None
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            try:
                parsed_limit = int(limit_expr.this)
            except (TypeError, ValueError):
                parsed_limit = None

        if parsed_limit is None or parsed_limit <= 0 or parsed_limit > max_rows:
            tree = tree.limit(max_rows)
            limit_enforced = True
        else:
            applied_limit = parsed_limit

    validated_sql = tree.sql(dialect=dialect)
    return {
        "is_valid": True,
        "validated_sql": validated_sql,
        "tables_used": referenced_tables,
        "applied_limit": applied_limit,
        "limit_enforced": limit_enforced,
    }
