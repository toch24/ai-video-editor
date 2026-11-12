"""Creator profile: explicit preferences plus measured statistics with provenance.

Every learned value carries its sample count, the number of timelines it came from,
where it was measured (editor timeline vs. rendered output) and a confidence level.
Nothing in here is a hard-coded "style": defaults live in ``style.defaults`` and are
labelled with ``Provenance.DEFAULT`` wherever they are used.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ai_video_editor.domain.common import Provenance, Record, utcnow

# Profiles built by the evaluation harness carry this name prefix. They are leave-one-out
# variants scoped to a held-out project, so everyday planning must never pick them.
EVAL_PROFILE_PREFIX = "eval:"


class Confidence(StrEnum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_ORDER = [Confidence.NONE, Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH]


def confidence_for(samples: int, sources: int) -> Confidence:
    """Confidence from the number of observations and of independent timelines.

    One or two projects never yield more than LOW confidence, however many shots they
    contain: they say little about how a creator edits in general.
    """
    if samples <= 0 or sources <= 0:
        return Confidence.NONE
    by_samples = (
        Confidence.LOW if samples < 8 else Confidence.MEDIUM if samples < 30 else Confidence.HIGH
    )
    by_sources = (
        Confidence.LOW if sources <= 2 else Confidence.MEDIUM if sources <= 5 else Confidence.HIGH
    )
    return min(by_samples, by_sources, key=_ORDER.index)


class Distribution(BaseModel):
    n: int
    mean: float
    median: float
    p10: float
    p25: float
    p75: float
    p90: float
    min: float
    max: float

    @classmethod
    def from_values(cls, values: list[float] | np.ndarray) -> Distribution | None:
        arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
        if arr.size == 0:
            return None
        q = np.percentile(arr, [10, 25, 50, 75, 90])
        return cls(
            n=int(arr.size),
            mean=float(arr.mean()),
            median=float(q[2]),
            p10=float(q[0]),
            p25=float(q[1]),
            p75=float(q[3]),
            p90=float(q[4]),
            min=float(arr.min()),
            max=float(arr.max()),
        )

    def quantile(self, q: float) -> float:
        """Piecewise-linear quantile through the stored percentiles."""
        xs = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
        ys = [self.min, self.p10, self.p25, self.median, self.p75, self.p90, self.max]
        return float(np.interp(min(max(q, 0.0), 1.0), xs, ys))

    def scaled(self, factor: float) -> Distribution:
        data = self.model_dump()
        for key in ("mean", "median", "p10", "p25", "p75", "p90", "min", "max"):
            data[key] = data[key] * factor
        return Distribution.model_validate(data)


class Stat(BaseModel):
    """A scalar estimate with provenance."""

    value: float
    n: int
    sources: int = 1
    provenance: Provenance
    confidence: Confidence
    ci_low: float | None = None
    ci_high: float | None = None
    note: str | None = None


class DistStat(BaseModel):
    """A distribution estimate with provenance."""

    distribution: Distribution
    sources: int = 1
    provenance: Provenance
    confidence: Confidence
    note: str | None = None


class PacingBin(BaseModel):
    position_start: float
    position_end: float
    median_shot_seconds: float
    n: int


class BeatAlignment(BaseModel):
    """How often cuts land near a music beat, compared with chance."""

    aligned_fraction: float
    chance_fraction: float
    lift: float  # aligned / chance; ~1 means no relationship
    tolerance_seconds: float
    n_cuts: int
    sources: int
    provenance: Provenance
    confidence: Confidence


class EditDriver(StrEnum):
    """What primarily decides where cuts go. Measured, not tied to a genre."""

    SPEECH = "speech"  # cuts follow what people say (vlogs, interviews, dialogue scenes)
    MUSIC = "music"  # cuts follow a music track (montages, music videos, trailers)
    VISUAL = "visual"  # cuts follow picture content/pacing (b-roll sequences, silent films)
    MIXED = "mixed"  # speech backbone with music/visual interludes


class Ordering(StrEnum):
    CHRONOLOGICAL = "chronological"  # by capture time
    SOURCE = "source"  # by file name / position in source media
    SCRIPT = "script"  # follow a script or outline text
    FREE = "free"  # the planner chooses


class ProfileStatistics(BaseModel):
    timelines_analyzed: int = 0
    rendered_references_analyzed: int = 0
    program_duration: DistStat | None = None
    shot_duration: DistStat | None = None
    shot_duration_by_section: dict[str, DistStat] = Field(default_factory=dict)
    pacing_curve: list[PacingBin] = Field(default_factory=list)
    overlay_duration: DistStat | None = None
    overlay_coverage: Stat | None = None
    overlays_per_minute: Stat | None = None
    transition_rates: dict[str, Stat] = Field(default_factory=dict)
    transition_durations: dict[str, Stat] = Field(default_factory=dict)
    starts_with_fade_in: Stat | None = None
    ends_with_fade_out: Stat | None = None
    speed_change_rate: Stat | None = None
    speech_coverage: Stat | None = None
    music_presence: Stat | None = None
    beat_alignment: BeatAlignment | None = None
    beats_per_shot: DistStat | None = None
    chronology: Stat | None = None
    jump_cut_rate: Stat | None = None
    jump_cut_cover_rate: Stat | None = None  # share of jump cuts hidden under a cutaway
    speech_padding_pre: DistStat | None = None
    speech_padding_post: DistStat | None = None
    # Pause tightening (timeline seconds): pauses left inside a speech clip, pauses the
    # creator cut out of a take with a jump cut (their original length), and the longest
    # pause they keep, inferred from both.
    kept_pause: DistStat | None = None
    removed_pause: DistStat | None = None
    max_kept_pause: Stat | None = None
    intro_speech_ratio: Stat | None = None
    source_selectivity: Stat | None = None
    video_track_count: Stat | None = None
    audio_track_count: Stat | None = None
    effects_seen: dict[str, int] = Field(default_factory=dict)
    inferred_driver: EditDriver | None = None
    driver_evidence: str | None = None
    inferred_ordering: Ordering | None = None
    ordering_evidence: str | None = None


class ExplicitPreferences(BaseModel):
    """User-entered constraints. These always override measured statistics."""

    # A NaN preference would silently disable every range check downstream.
    model_config = ConfigDict(allow_inf_nan=False)

    target_duration_seconds: float | None = None
    aspect_ratio: str | None = None  # "16:9", "9:16", "1:1", "2.39:1", ...
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    fit: str | None = None  # "crop" or "pad"
    avoid_transitions: list[str] = Field(default_factory=list)
    captions: bool | None = None
    burn_in_captions: bool | None = None
    music_required: bool | None = None
    loudness_target_lufs: float | None = None
    min_shot_seconds: float | None = None
    max_shot_seconds: float | None = None
    # Longest pause to keep inside speech; longer ones are cut out with a jump cut.
    max_pause_seconds: float | None = Field(default=None, gt=0)
    driver: EditDriver | None = None
    ordering: Ordering | None = None
    notes: str | None = None


class PreferenceAdjustments(BaseModel):
    """Transparent, shrunk adjustments derived from user corrections."""

    duration_scale: Stat | None = None
    transition_bias: dict[str, Stat] = Field(default_factory=dict)
    order_changes: int = 0
    events_used: int = 0
    notes: list[str] = Field(default_factory=list)


class CreatorProfile(Record):
    name: str
    version: int = 1
    parent_profile_id: str | None = None
    scope_tags: list[str] = Field(default_factory=list)  # empty = all of this creator's work
    source_timeline_ids: list[str] = Field(default_factory=list)
    explicit_preferences: ExplicitPreferences = Field(default_factory=ExplicitPreferences)
    statistics: ProfileStatistics = Field(default_factory=ProfileStatistics)
    adjustments: PreferenceAdjustments = Field(default_factory=PreferenceAdjustments)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
