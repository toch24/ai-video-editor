"""Shared primitives for all domain records."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


class Record(BaseModel):
    """A persisted catalog record. Unknown fields are ignored so older data keeps loading."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    schema_version: int = SCHEMA_VERSION
    id: str


class Provenance(StrEnum):
    TIMELINE = "timeline"  # measured from an imported editor timeline
    RENDERED_OUTPUT = "rendered_output"  # inferred from a final rendered video only
    EXPLICIT = "explicit"  # entered by the user
    FEEDBACK = "feedback"  # derived from user corrections
    DEFAULT = "default"  # built-in fallback, not learned from this creator
    ANALYSIS = "analysis"  # computed from footage analysis
    MODEL = "model"  # produced by an ML model or LLM


class StageStatus(StrEnum):
    PENDING = "pending"
    COMPLETE = "complete"
    FAILED = "failed"
    SKIPPED = "skipped"  # intentionally not run (e.g. no audio stream)
    UNAVAILABLE = "unavailable"  # the capability is not installed/configured


class StageResult(BaseModel):
    """Status of one analysis stage for one asset, with enough detail to reproduce it."""

    status: StageStatus
    method: str | None = None
    model: str | None = None
    params_hash: str | None = None
    updated_at: datetime = Field(default_factory=utcnow)
    error: str | None = None
    detail: dict[str, object] = Field(default_factory=dict)
