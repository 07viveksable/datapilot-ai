"""Database ORM metadata models and Phase 3 request schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import DateTime, Engine, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SYSTEM_TABLES = frozenset({"datapilot_datasets"})


class Base(DeclarativeBase):
    """Declarative base for internal DataPilot AI metadata tables."""


class DatasetRegistry(Base):
    """Tracks datasets loaded into MySQL so analytics queries stay scoped to approved tables."""

    __tablename__ = "datapilot_datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    table_name: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    source_version: Mapped[str] = mapped_column(String(16), nullable=False, default="cleaned")
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )


class LoadDatasetToDbRequest(BaseModel):
    """Options for storing an uploaded or cleaned dataset into MySQL."""

    version: Literal["cleaned", "original"] = "cleaned"
    table_name: str | None = Field(default=None, max_length=64)
    if_exists: Literal["auto_rename", "fail", "replace"] = "auto_rename"


def init_metadata_tables(engine: Engine) -> None:
    """Create internal metadata tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)
