"""Versioned edit-plan schema: the human-editable, renderer-independent result.

Tracks:
- ``V1`` is the primary picture and carries its own source sound. It must be gapless.
- ``V2`` holds cutaways/overlays that replace the V1 picture for their duration while
  V1 sound continues underneath (classic B-roll over dialogue).
- ``M1`` holds music or other audio-only beds mixed under the program.

A crossfade on a V1 clip means it overlaps the previous V1 clip by the transition
duration. Dip-to-black fades out of the previous clip and into this one without overlap.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_video_editor.domain.common import SCHEMA_VERSION, utcnow
from ai_video_editor.domain.profile import EditDriver, Ordering


class Track(StrEnum):
    V1 = "V1"
    V2 = "V2"
    M1 = "M1"


class _Strict(BaseModel):
    # NaN/inf compare False against every range check and serialize as null, which would
    # make the stored plan unloadable; refuse them at the boundary.
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class PlanTransition(_Strict):
    type: Literal["cut", "crossfade", "dip_to_black"] = "cut"
    duration_seconds: float = Field(default=0.0, ge=0.0)


class PlanClip(_Strict):
    id: str
    track: Track = Track.V1
    media_asset_id: str
    shot_id: str | None = None
    candidate_id: str | None = None
    source_start_seconds: float
    source_end_seconds: float
    timeline_start_seconds: float
    speed: float = Field(default=1.0, gt=0.0)
    transition_in: PlanTransition = Field(default_factory=PlanTransition)
    use_source_audio: bool = True
    gain_db: float = 0.0
    fade_in_seconds: float = Field(default=0.0, ge=0.0)
    fade_out_seconds: float = Field(default=0.0, ge=0.0)
    rationale: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    score: float | None = None

    @property
    def source_duration(self) -> float:
        return self.source_end_seconds - self.source_start_seconds

    @property
    def timeline_duration(self) -> float:
        return self.source_duration / self.speed

    @property
    def timeline_end_seconds(self) -> float:
        return self.timeline_start_seconds + self.timeline_duration


class OutputSettings(_Strict):
    width: int = Field(default=1920, ge=16)
    height: int = Field(default=1080, ge=16)
    fps: float = Field(default=30.0, gt=0)
    fit: Literal["crop", "pad"] = "crop"
    audio_sample_rate: int = 48000
    loudness_target_lufs: float | None = None
    fade_in_seconds: float = Field(default=0.0, ge=0.0)
    fade_out_seconds: float = Field(default=0.0, ge=0.0)


class CaptionSettings(_Strict):
    enabled: bool = False
    burn_in: bool = False
    max_chars_per_line: int = Field(default=42, ge=10)
    max_lines: int = Field(default=2, ge=1)


class PlannerInfo(_Strict):
    name: str
    version: str
    provider: str | None = None
    model: str | None = None
    prompt_hash: str | None = None
    seed: int | None = None
    profile_id: str | None = None
    profile_version: int | None = None
    conditions: dict[str, bool] = Field(default_factory=dict)


class EditPlan(_Strict):
    schema_version: int = SCHEMA_VERSION
    id: str
    project_id: str
    parent_plan_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    planner: PlannerInfo
    driver: EditDriver
    ordering: Ordering
    target_duration_seconds: float = Field(gt=0)
    duration_tolerance_seconds: float = Field(default=1.0, ge=0)
    output: OutputSettings = Field(default_factory=OutputSettings)
    captions: CaptionSettings = Field(default_factory=CaptionSettings)
    duck_music_under_speech: bool = True
    music_duck_db: float = -12.0
    instructions: str | None = None
    clips: list[PlanClip] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def track_clips(self, track: Track) -> list[PlanClip]:
        return sorted(
            (c for c in self.clips if c.track == track), key=lambda c: c.timeline_start_seconds
        )

    @property
    def program_duration(self) -> float:
        primary = self.track_clips(Track.V1)
        return max((c.timeline_end_seconds for c in primary), default=0.0)

    def clip(self, clip_id: str) -> PlanClip | None:
        return next((c for c in self.clips if c.id == clip_id), None)
