"""Centralized application configuration loaded from environment variables.

Uses Pydantic Settings so values can be supplied via a local `.env` file or
system environment variables without ever hardcoding secrets in source code.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent
_PLACEHOLDER_PREFIXES = ("your_", "replace_", "changeme", "example")


def _is_real_secret(secret: SecretStr) -> bool:
    """Return True if a SecretStr contains a non-empty, non-placeholder value."""
    value = secret.get_secret_value().strip()
    if not value:
        return False
    lowered = value.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


class Settings(BaseSettings):
    """Typed application settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application
    APP_NAME: str = Field(default="DataPilot AI")
    APP_ENV: str = Field(default="development")
    DEBUG: bool = Field(default=False)

    # Google Gemini API
    GEMINI_API_KEY: SecretStr = Field(default=SecretStr(""))
    GEMINI_MODEL: str = Field(default="gemini-2.5-flash")

    # MySQL Database (read-write for storing cleaned datasets)
    DB_HOST: str = Field(default="localhost")
    DB_PORT: int = Field(default=3306, ge=1, le=65535)
    DB_NAME: str = Field(default="datapilot_ai")
    DB_USER: str = Field(default="datapilot_user")
    DB_PASSWORD: SecretStr = Field(default=SecretStr(""))

    # MySQL Read-Only Account (for executing AI-generated analytics SQL in Phase 5+)
    DB_READONLY_USER: str = Field(default="")
    DB_READONLY_PASSWORD: SecretStr = Field(default=SecretStr(""))

    # Upload & Query Guardrails
    MAX_UPLOAD_SIZE_MB: int = Field(default=25, ge=1, le=500)
    MAX_UPLOAD_ROWS: int = Field(default=100_000, ge=1)
    QUERY_ROW_LIMIT: int = Field(default=500, ge=1, le=10_000)
    QUERY_TIMEOUT_SECONDS: int = Field(default=15, ge=1, le=120)

    # Local Storage Paths
    DATA_DIR: Path = Field(default=BASE_DIR / "data")
    REPORTS_DIR: Path = Field(default=BASE_DIR / "reports")

    def is_gemini_configured(self) -> bool:
        """Check whether a non-placeholder Gemini API key and model are set."""
        return _is_real_secret(self.GEMINI_API_KEY) and bool(self.GEMINI_MODEL.strip())

    def is_database_configured(self) -> bool:
        """Check whether required MySQL connection settings are populated."""
        return all(
            [
                bool(self.DB_HOST.strip()),
                bool(self.DB_NAME.strip()),
                bool(self.DB_USER.strip()),
            ]
        )

    def safe_summary(self) -> dict[str, Any]:
        """Return non-sensitive configuration metadata safe for logs and health checks."""
        return {
            "app_name": self.APP_NAME,
            "app_env": self.APP_ENV,
            "gemini_model": self.GEMINI_MODEL,
            "gemini_configured": self.is_gemini_configured(),
            "db_host": self.DB_HOST,
            "db_port": self.DB_PORT,
            "db_name": self.DB_NAME,
            "database_configured": self.is_database_configured(),
            "max_upload_size_mb": self.MAX_UPLOAD_SIZE_MB,
            "max_upload_rows": self.MAX_UPLOAD_ROWS,
            "query_row_limit": self.QUERY_ROW_LIMIT,
            "query_timeout_seconds": self.QUERY_TIMEOUT_SECONDS,
        }


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Call `get_settings.cache_clear()` in tests when environment variables change.
    """
    return Settings()
