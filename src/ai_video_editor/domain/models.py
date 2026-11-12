"""Core catalog records: projects, media, shots, transcripts, timelines and feedback.

Source time (seconds into a media file) and timeline time (seconds into an edit) are
always stored in separately named fields and never mixed.
"""

from __future__ import annotations

import bisect
import math
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from ai_video_editor.domain.common import Provenance, Record, StageResult, StageStatus, utcnow

# --------------------------------------------------------------------------- projects


class Project(Record):
    name: str
    # Free-form labels such as "travel", "vlog", "tutorial", "film". They scope creator
    # profiles (a creator may cut vlogs differently from travel videos) but no code path
    # branches on a specific tag.
    content_tags: list[str] = Field(default_factory=list)
    description: str | None = None
    media_roots: list[str] = Field(default_factory=list)
    # True when every raw clip the creator had for this project is in the catalog, which
    # makes "not selected" footage meaningful as a negative example.
    footage_complete: bool = False
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- media


class MediaRole(StrEnum):
    FOOTAGE = "footage"
    MUSIC = "music"
    REFERENCE_RENDER = "reference_render"  # a creator's finished video
    OTHER = "other"


class AssetStatus(StrEnum):
    OK = "ok"
    UNREADABLE = "unreadable"
    MISSING = "missing"
    DUPLICATE = "duplicate"


class MediaAsset(Record):
    project_id: str
    role: MediaRole = MediaRole.FOOTAGE
    path: str
    filename: str
    size_bytes: int
    mtime: float
    duration_seconds: float | None = None
    has_video: bool = False
    has_audio: bool = False
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    rotation: int = 0
    video_codec: str | None = None
    audio_codec: str | None = None
    audio_channels: int | None = None
    audio_sample_rate: int | None = None
    creation_time: datetime | None = None
    start_timecode: str | None = None
    content_hash: str | None = None
    hash_method: str | None = None
    status: AssetStatus = AssetStatus.OK
    duplicate_of: str | None = None
    error_details: str | None = None
    analysis: dict[str, StageResult] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def usable(self) -> bool:
        return self.status == AssetStatus.OK and self.duration_seconds is not None

    @property
    def display_size(self) -> tuple[int, int] | None:
        if self.width is None or self.height is None:
            return None
        if abs(self.rotation) % 180 == 90:
            return self.height, self.width
        return self.width, self.height

    def stage(self, name: str) -> StageResult | None:
        return self.analysis.get(name)

    def stage_complete(self, name: str) -> bool:
        result = self.analysis.get(name)
        return result is not None and result.status == StageStatus.COMPLETE


# --------------------------------------------------------------------------- analysis


class QualitySignals(BaseModel):
    """Cheap, model-free visual signals computed from downscaled sampled frames."""

    sharpness: float | None = None  # variance of the Laplacian, higher is sharper
    brightness: float | None = None  # mean luma 0..1
    contrast: float | None = None  # luma standard deviation 0..1
    motion: float | None = None  # mean absolute luma change between samples 0..1
    black_ratio: float | None = None  # fraction of samples that are near-black
    method: str = "luma-v1"


class Shot(Record):
    """A detected segment of one media asset. Not necessarily a camera cut."""

    project_id: str
    media_asset_id: str
    index: int
    source_start_seconds: float
    source_end_seconds: float
    detection_method: str
    representative_frame_paths: list[str] = Field(default_factory=list)
    transcript_text: str | None = None
    speech_ratio: float | None = None  # fraction of the shot covered by transcribed speech
    visual_description: str | None = None
    shot_type: str | None = None
    camera_motion: str | None = None
    tags: list[str] = Field(default_factory=list)
    quality: QualitySignals | None = None
    dhash: str | None = None
    embedding_ref: str | None = None

    @property
    def duration_seconds(self) -> float:
        return self.source_end_seconds - self.source_start_seconds


class Word(BaseModel):
    start: float
    end: float
    text: str
    probability: float | None = None


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word] | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class _LookupCache:
    """A derived lookup structure kept on a model. It is never part of the model's value:
    all caches compare equal, so a model that answered a query still equals its copy."""

    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value: tuple[list[TranscriptSegment], int, list[float], list[float],
                          list[int]] | None = None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _LookupCache)

    __hash__ = None  # type: ignore[assignment]


class Transcript(Record):
    media_asset_id: str
    language: str | None = None
    provider: str
    model: str | None = None
    segments: list[TranscriptSegment] = Field(default_factory=list)

    _index: _LookupCache = PrivateAttr(default_factory=lambda: _LookupCache())

    def _segment_index(self) -> tuple[list[float], list[float], list[int]]:
        """(starts, running max of ends, original positions), all in start order.

        Built once per segments list (rebuilt when the list object or its length changes;
        editing a segment's times in place is not detected, so replace the list instead).
        The list itself is held, not its ``id()``, which a later list could reuse.
        """
        segs = self.segments
        cached = self._index.value
        if cached is None or cached[0] is not segs or cached[1] != len(segs):
            order = sorted(range(len(segs)), key=lambda i: segs[i].start)
            starts = [segs[i].start for i in order]
            reach: list[float] = []
            top = -math.inf
            for i in order:
                top = max(top, segs[i].end)
                reach.append(top)
            cached = (segs, len(segs), starts, reach, order)
            self._index.value = cached
        return cached[2], cached[3], cached[4]

    def _overlapping(self, start: float, end: float) -> list[int]:
        """Positions (in list order) of segments that can overlap [start, end]; O(log n + k)."""
        if not self.segments or not end > start:
            return []
        starts, reach, order = self._segment_index()
        lo = bisect.bisect_right(reach, start)  # earlier prefixes all end at or before start
        hi = bisect.bisect_left(starts, end)  # later segments start at or after end
        return sorted(order[lo:hi])

    def speech_seconds_between(self, start: float, end: float) -> float:
        total = 0.0
        for i in self._overlapping(start, end):
            seg = self.segments[i]
            overlap = min(end, seg.end) - max(start, seg.start)
            if overlap > 0:
                total += overlap
        return total

    def text_between(self, start: float, end: float) -> str:
        parts = []
        for i in self._overlapping(start, end):
            seg = self.segments[i]
            overlap = min(end, seg.end) - max(start, seg.start)
            if overlap > 0.5 * max(seg.end - seg.start, 1e-6):
                parts.append(seg.text.strip())
        return " ".join(p for p in parts if p)


class AudioFeatures(Record):
    media_asset_id: str
    method: str
    duration_seconds: float
    hop_seconds: float
    mean_loudness_db: float | None = None
    peak_db: float | None = None
    silence_ranges: list[tuple[float, float]] = Field(default_factory=list)
    tempo_bpm: float | None = None
    beat_times: list[float] = Field(default_factory=list)
    onset_times: list[float] = Field(default_factory=list)
    energy_curve_path: str | None = None  # .npy of per-hop RMS in dBFS
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- timelines


class TrackKind(StrEnum):
    VIDEO = "video"
    AUDIO = "audio"


class TransitionType(StrEnum):
    CUT = "cut"
    CROSSFADE = "crossfade"
    DIP_TO_BLACK = "dip_to_black"
    FADE_IN = "fade_in"
    FADE_OUT = "fade_out"
    OTHER = "other"


class Transition(BaseModel):
    type: TransitionType = TransitionType.CUT
    duration_seconds: float = 0.0
    raw_name: str | None = None


class EffectInfo(BaseModel):
    name: str
    kind: str | None = None
    supported: bool = False
    parameters: dict[str, Any] = Field(default_factory=dict)


class ImportStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"  # imported with unmapped clips or unsupported features
    FAILED = "failed"


class ReferenceTimeline(Record):
    project_id: str
    name: str
    source_format: str
    raw_import_path: str  # copy kept under the data dir for reproducible re-imports
    original_path: str | None = None
    import_status: ImportStatus
    frame_rate: float | None = None
    duration_seconds: float | None = None
    video_track_count: int = 0
    audio_track_count: int = 0
    # A rendered-only reference has no editor timeline; its decisions are detected cuts.
    provenance: Provenance = Provenance.TIMELINE
    render_asset_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    imported_at: datetime = Field(default_factory=utcnow)


class EditDecision(Record):
    """One source range placed on a timeline track."""

    reference_timeline_id: str
    media_asset_id: str | None = None  # None when the source could not be mapped
    source_name: str | None = None
    source_path_hint: str | None = None
    source_start_seconds: float
    source_end_seconds: float
    timeline_start_seconds: float
    timeline_end_seconds: float
    track_kind: TrackKind
    track_index: int  # 1-based within its kind, V1 is the primary picture
    track_name: str | None = None
    order_index: int
    speed: float = 1.0
    transition_in: Transition | None = None
    transition_out: Transition | None = None
    effects: list[EffectInfo] = Field(default_factory=list)
    mapping_confidence: float = 0.0
    mapping_method: str | None = None
    provenance: Provenance = Provenance.TIMELINE

    @property
    def timeline_duration(self) -> float:
        return self.timeline_end_seconds - self.timeline_start_seconds

    @property
    def source_duration(self) -> float:
        return self.source_end_seconds - self.source_start_seconds


class EditExample(Record):
    """A real historical editing decision (or a known non-selection) with its context.

    Examples are evidence for retrieval, not rules.
    """

    reference_timeline_id: str | None = None
    edit_decision_id: str | None = None
    feedback_event_id: str | None = None
    media_asset_id: str | None = None
    shot_id: str | None = None
    selected: bool = True
    category: str = "unknown"  # "speech", "visual" or "overlay"
    track: str = "V1"
    position_norm: float | None = None  # 0..1 position in the timeline
    section: str | None = None  # intro / body / outro
    timeline_duration_seconds: float | None = None
    source_duration_seconds: float | None = None
    in_offset_norm: float | None = None  # where in the shot the in-point fell
    previous_category: str | None = None
    next_category: str | None = None
    cut_on_beat: bool | None = None
    speech_aligned: bool | None = None
    transition_in: str | None = None
    features: dict[str, float] = Field(default_factory=dict)
    text: str = ""
    content_tags: list[str] = Field(default_factory=list)
    mapping_confidence: float = 1.0
    provenance: Provenance = Provenance.TIMELINE


# --------------------------------------------------------------------------- feedback


class FeedbackType(StrEnum):
    KEEP = "keep"
    REJECT = "reject"
    TRIM = "trim"
    REORDER = "reorder"
    REPLACE = "replace"
    ADD = "add"
    TRANSITION = "transition"
    SPEED = "speed"
    APPROVE = "approve"
    NOTE = "note"


class FeedbackEvent(Record):
    edit_plan_id: str
    revised_plan_id: str | None = None
    profile_id: str | None = None
    event_type: FeedbackType
    clip_id: str | None = None
    original_decision: dict[str, Any] | None = None
    revised_decision: dict[str, Any] | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None
    source: str = "cli"  # "cli", "corrections_file" or "nle_reimport"
    created_at: datetime = Field(default_factory=utcnow)
