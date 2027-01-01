"""MySQL table creation, duplicate table handling, and schema inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Engine,
    Float,
    String,
    Text,
    delete,
    inspect,
    text,
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.types import TypeEngine

from app.database.connection import DatabaseConnectionError, format_db_error, get_engine
from app.database.models import SYSTEM_TABLES, DatasetRegistry, init_metadata_tables
from app.services.file_service import load_dataset_dataframe, save_metadata
from app.services.profiling_service import build_column_rename_map, infer_datetime_series
from app.utils.config import Settings, get_settings
from app.utils.security import sanitize_table_name


class TableExistsError(ValueError):
    """Raised when a target table already exists and `if_exists='fail'` is requested."""


class TableNotFoundError(FileNotFoundError):
    """Raised when a requested database table does not exist."""


def _prepare_dataframe_for_sql(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure SQL-safe column names and restore datetime types serialized in CSVs."""
    prepared = df.copy(deep=True)
    rename_map = build_column_rename_map(prepared.columns)
    prepared.columns = [rename_map[str(col)] for col in prepared.columns]

    for col in prepared.columns:
        dt_series = infer_datetime_series(prepared[col])
        if dt_series is not None:
            prepared[col] = dt_series

    return prepared


def infer_sqlalchemy_types(df: pd.DataFrame) -> dict[str, TypeEngine]:
    """Map each DataFrame column to an appropriate SQLAlchemy column type."""
    dtype_map: dict[str, TypeEngine] = {}

    for col in df.columns:
        col_name = str(col)
        series = df[col]

        if pd.api.types.is_bool_dtype(series):
            dtype_map[col_name] = Boolean()
        elif pd.api.types.is_integer_dtype(series):
            dtype_map[col_name] = BigInteger()
        elif pd.api.types.is_float_dtype(series):
            dtype_map[col_name] = Float(precision=53)
        elif pd.api.types.is_datetime64_any_dtype(series):
            dtype_map[col_name] = DateTime()
        else:
            non_null = series.dropna().astype("string")
            max_len = int(non_null.str.len().max()) if len(non_null) > 0 else 0
            if max_len > 255:
                dtype_map[col_name] = Text()
            else:
                dtype_map[col_name] = String(255)

    return dtype_map


def resolve_table_name(
    engine: Engine,
    desired_name: str,
    if_exists: Literal["auto_rename", "fail", "replace"] = "auto_rename",
) -> tuple[str, Literal["fail", "replace"]]:
    """Resolve duplicate table names safely and protect internal system tables."""
    base_name = sanitize_table_name(desired_name)
    if base_name in SYSTEM_TABLES:
        base_name = f"{base_name}_data"[:64]

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())

    if base_name not in existing_tables:
        return base_name, "fail"

    if if_exists == "fail":
        raise TableExistsError(
            f"Table '{base_name}' already exists in the database. "
            "Choose a different table name or use 'auto_rename'."
        )

    if if_exists == "replace":
        return base_name, "replace"

    suffix = 2
    while True:
        suffix_str = f"_{suffix}"
        max_prefix_len = 64 - len(suffix_str)
        candidate = f"{base_name[:max_prefix_len].rstrip('_')}{suffix_str}"
        if candidate not in existing_tables and candidate not in SYSTEM_TABLES:
            return candidate, "fail"
        suffix += 1


def store_dataset_in_database(
    dataset_id: str,
    version: Literal["cleaned", "original"] = "cleaned",
    table_name: str | None = None,
    if_exists: Literal["auto_rename", "fail", "replace"] = "auto_rename",
    data_dir: Path | None = None,
    settings: Settings | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Load a local dataset into MySQL, create its table automatically, and return schema."""
    cfg = settings or get_settings()
    df, metadata, dataset_dir = load_dataset_dataframe(
        dataset_id=dataset_id,
        version=version,
        data_dir=data_dir,
        settings=cfg,
    )
    prepared_df = _prepare_dataframe_for_sql(df)
    desired = table_name or metadata["original_filename"]

    owns_engine = engine is None
    db_engine = engine or get_engine(cfg, readonly=False)

    try:
        init_metadata_tables(db_engine)
        final_table_name, pandas_if_exists = resolve_table_name(
            db_engine,
            desired_name=desired,
            if_exists=if_exists,
        )
        dtype_map = infer_sqlalchemy_types(prepared_df)

        prepared_df.to_sql(
            name=final_table_name,
            con=db_engine,
            if_exists=pandas_if_exists,
            index=False,
            dtype=dtype_map,
            chunksize=1000,
        )

        with Session(db_engine) as session:
            session.execute(
                delete(DatasetRegistry).where(DatasetRegistry.table_name == final_table_name)
            )
            session.add(
                DatasetRegistry(
                    dataset_id=metadata["dataset_id"],
                    table_name=final_table_name,
                    original_filename=metadata["original_filename"],
                    source_version=version,
                    row_count=int(len(prepared_df)),
                    column_count=int(len(prepared_df.columns)),
                )
            )
            session.commit()

        metadata["mysql_table"] = final_table_name
        metadata["mysql_source_version"] = version
        save_metadata(dataset_dir, metadata)

        schema_info = get_table_schema(final_table_name, engine=db_engine, settings=cfg)
        return {
            "dataset_id": metadata["dataset_id"],
            "original_filename": metadata["original_filename"],
            "source_version": version,
            "requested_table_name": sanitize_table_name(desired),
            "table_name": final_table_name,
            "auto_renamed": final_table_name != sanitize_table_name(desired),
            "rows_inserted": int(len(prepared_df)),
            "column_count": int(len(prepared_df.columns)),
            "schema": schema_info["columns"],
        }
    except TableExistsError:
        raise
    except SQLAlchemyError as exc:
        raise DatabaseConnectionError(format_db_error(exc, cfg)) from exc
    finally:
        if owns_engine:
            db_engine.dispose()


def _inspect_single_table(engine: Engine, table_name: str) -> dict[str, Any]:
    """Inspect columns, SQL types, and row count for an existing table."""
    inspector = inspect(engine)
    columns_raw = inspector.get_columns(table_name)
    quoted_table = engine.dialect.identifier_preparer.quote_identifier(table_name)

    with engine.connect() as conn:
        row_count = conn.execute(text(f"SELECT COUNT(*) FROM {quoted_table}")).scalar() or 0

    columns = [
        {
            "name": col["name"],
            "type": str(col["type"]),
            "nullable": bool(col.get("nullable", True)),
        }
        for col in columns_raw
    ]
    return {
        "table_name": table_name,
        "row_count": int(row_count),
        "column_count": len(columns),
        "columns": columns,
    }


def list_tables_and_schemas(
    engine: Engine | None = None,
    include_system_tables: bool = False,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Return available tables and their column schemas from the database."""
    cfg = settings or get_settings()
    owns_engine = engine is None
    db_engine = engine or get_engine(cfg, readonly=True)

    try:
        inspector = inspect(db_engine)
        table_names = sorted(inspector.get_table_names())
        results: list[dict[str, Any]] = []
        for tbl in table_names:
            if not include_system_tables and tbl in SYSTEM_TABLES:
                continue
            results.append(_inspect_single_table(db_engine, tbl))
        return results
    except SQLAlchemyError as exc:
        raise DatabaseConnectionError(format_db_error(exc, cfg)) from exc
    finally:
        if owns_engine:
            db_engine.dispose()


def get_table_schema(
    table_name: str,
    engine: Engine | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Return schema details and row count for a specific table."""
    cfg = settings or get_settings()
    owns_engine = engine is None
    db_engine = engine or get_engine(cfg, readonly=True)

    try:
        inspector = inspect(db_engine)
        clean_name = table_name.strip()
        if not clean_name or not inspector.has_table(clean_name):
            raise TableNotFoundError(f"Table '{table_name}' was not found in the database.")
        return _inspect_single_table(db_engine, clean_name)
    except TableNotFoundError:
        raise
    except SQLAlchemyError as exc:
        raise DatabaseConnectionError(format_db_error(exc, cfg)) from exc
    finally:
        if owns_engine:
            db_engine.dispose()
