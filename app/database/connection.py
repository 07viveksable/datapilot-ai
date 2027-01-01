"""SQLAlchemy / PyMySQL database connection management.

Builds safe MySQL connection URLs from Settings, tests connectivity with clear
secret-redacted errors, and supports read-only credentials for analytics queries.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

from app.utils.config import Settings, get_settings
from app.utils.security import redact_secrets


class DatabaseConnectionError(RuntimeError):
    """Raised when connecting to or querying the MySQL database fails."""


def _secret_values(settings: Settings) -> list[str]:
    """Collect configured database passwords for redaction in error messages."""
    return [
        settings.DB_PASSWORD.get_secret_value(),
        settings.DB_READONLY_PASSWORD.get_secret_value(),
        settings.GEMINI_API_KEY.get_secret_value(),
    ]


def build_mysql_url(
    settings: Settings | None = None,
    readonly: bool = False,
) -> tuple[URL, bool]:
    """Construct a SQLAlchemy URL for MySQL + PyMySQL without exposing raw secrets.

    Returns `(url, using_readonly_account)`.
    """
    cfg = settings or get_settings()
    if not cfg.is_database_configured():
        raise DatabaseConnectionError(
            "Database configuration is incomplete. Check DB_HOST, DB_NAME, and DB_USER in .env."
        )

    use_ro = readonly and bool(cfg.DB_READONLY_USER.strip())
    username = cfg.DB_READONLY_USER.strip() if use_ro else cfg.DB_USER.strip()
    password = (
        cfg.DB_READONLY_PASSWORD.get_secret_value()
        if use_ro
        else cfg.DB_PASSWORD.get_secret_value()
    )

    url = URL.create(
        drivername="mysql+pymysql",
        username=username,
        password=password or None,
        host=cfg.DB_HOST.strip(),
        port=cfg.DB_PORT,
        database=cfg.DB_NAME.strip(),
        query={"charset": "utf8mb4"},
    )
    return url, use_ro


def format_db_error(exc: Exception, settings: Settings | None = None) -> str:
    """Convert a SQLAlchemy/PyMySQL error into a clear, secret-free user message."""
    cfg = settings or get_settings()
    raw = redact_secrets(str(exc), _secret_values(cfg))
    lowered = raw.lower()

    if "access denied" in lowered or "1045" in lowered:
        return (
            "MySQL authentication failed (Access Denied). "
            "Verify DB_USER and DB_PASSWORD in your .env file."
        )
    if "unknown database" in lowered or "1049" in lowered:
        return (
            f"MySQL database '{cfg.DB_NAME}' does not exist. "
            f"Create it first (CREATE DATABASE `{cfg.DB_NAME}`;) or update DB_NAME in .env."
        )
    if "can't connect" in lowered or "connection refused" in lowered or "2003" in lowered:
        return (
            f"Cannot connect to MySQL at {cfg.DB_HOST}:{cfg.DB_PORT}. "
            "Ensure the MySQL server is running and DB_HOST/DB_PORT are correct."
        )
    return f"Database error: {raw}"


def get_engine(
    settings: Settings | None = None,
    readonly: bool = False,
    database_url: str | URL | None = None,
) -> Engine:
    """Create a SQLAlchemy Engine for MySQL (or a custom test URL)."""
    cfg = settings or get_settings()
    if database_url is not None:
        return create_engine(database_url, pool_pre_ping=True, future=True)

    url, _ = build_mysql_url(cfg, readonly=readonly)
    return create_engine(
        url,
        pool_pre_ping=True,
        connect_args={
            "connect_timeout": 5,
            "read_timeout": cfg.QUERY_TIMEOUT_SECONDS,
            "write_timeout": cfg.QUERY_TIMEOUT_SECONDS,
        },
        future=True,
    )


def check_database_connection(
    settings: Settings | None = None,
    readonly: bool = False,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Verify database connectivity by running a lightweight `SELECT 1` probe."""
    cfg = settings or get_settings()
    using_readonly = readonly and bool(cfg.DB_READONLY_USER.strip())
    owns_engine = engine is None
    db_engine = engine or get_engine(cfg, readonly=readonly)

    try:
        with db_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            version = None
            if db_engine.dialect.name == "mysql":
                version = conn.execute(text("SELECT VERSION()")).scalar()

        return {
            "connected": True,
            "dialect": db_engine.dialect.name,
            "host": cfg.DB_HOST if db_engine.dialect.name == "mysql" else "local",
            "port": cfg.DB_PORT if db_engine.dialect.name == "mysql" else None,
            "database": cfg.DB_NAME if db_engine.dialect.name == "mysql" else "test",
            "using_readonly_account": using_readonly,
            "server_version": str(version) if version else None,
        }
    except SQLAlchemyError as exc:
        raise DatabaseConnectionError(format_db_error(exc, cfg)) from exc
    finally:
        if owns_engine:
            db_engine.dispose()
