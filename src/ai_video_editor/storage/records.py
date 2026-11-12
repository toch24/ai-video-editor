"""Auxiliary records for renders, evaluations and ratings."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from ai_video_editor.domain.common import Record, utcnow


class RenderRecord(Record):
    edit_plan_id: str
    output_path: str
    quality: str  # "draft" or "final"
    settings: dict[str, Any] = Field(default_factory=dict)
    qa_report_path: str | None = None
    succeeded: bool = False
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class EvaluationRecord(Record):
    run_id: str
    condition: str
    holdout_timeline_id: str
    edit_plan_id: str | None = None
    metrics: dict[str, float | None] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class RatingRecord(Record):
    edit_plan_id: str
    condition: str | None = None
    rater: str | None = None
    scores: dict[str, int] = Field(default_factory=dict)
    corrections_needed: int | None = None
    comment: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
