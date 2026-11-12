"""Objective similarity between a generated plan and the creator's own edit of the footage.

Each metric compares a candidate ``EditPlan`` with the decisions of a held-out reference
timeline (``style.statistics.load_context``). They measure *closeness to what the creator
did*, which is a proxy for style fidelity, not a measure of quality: a plan can differ from
the reference and still be a good edit.

Every metric returns ``None`` when it is undefined for the inputs (nothing to compare, not
enough matched clips, no beat grid) so that missing data is never averaged in as a perfect
or a zero score.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ai_video_editor.domain.models import AudioFeatures, EditDecision, TrackKind, TransitionType
from ai_video_editor.domain.plan import EditPlan, PlanClip, Track
from ai_video_editor.style.statistics import (
    BEAT_TOLERANCE,
    TimelineContext,
    kendall_tau,
    music_beats_on_timeline,
)

Direction = Literal["lower", "higher", "closer_to_1", "info"]

MIN_SHOT_SECONDS = 0.04  # same floor as the profile statistics: ignore one-frame slivers
MIN_BEATS = 4  # a beat grid needs a few beats before alignment means anything
QUANTILE_GRID = 1000
MIN_ORDER_MATCHES = 3


@dataclass(frozen=True)
class MetricInfo:
    direction: Direction
    unit: str
    description: str


METRICS: dict[str, MetricInfo] = {
    "duration_error_ratio": MetricInfo(
        "lower", "ratio", "|plan program - reference program| / reference program"),
    "shot_duration_wasserstein_log": MetricInfo(
        "lower", "ln seconds",
        "1-D Wasserstein distance between the V1 shot-duration distributions in log space "
        "(0.69 ≈ shots typically off by a factor of 2)"),
    "median_shot_ratio": MetricInfo(
        "closer_to_1", "ratio", "median plan V1 shot / median reference V1 shot"),
    "selection_precision": MetricInfo(
        "higher", "fraction", "share of the plan's source time (V1+V2) the creator also used"),
    "selection_recall": MetricInfo(
        "higher", "fraction",
        "share of the creator's mapped source time (video tracks) the plan also used"),
    "selection_f1": MetricInfo("higher", "fraction", "harmonic mean of selection precision "
                               "and recall"),
    "order_tau": MetricInfo(
        "higher", "Kendall tau",
        "rank agreement of plan V1 order vs reference order over clips matched by source "
        "overlap (needs >= 3 matches)"),
    "transition_rate_l1": MetricInfo(
        "lower", "L1 (0-2)", "L1 distance between V1 transition-type rate vectors"),
    "overlay_rate_diff": MetricInfo(
        "lower", "per minute", "|plan - reference| cutaways (V2 clips) per program minute"),
    "beat_alignment_diff": MetricInfo(
        "lower", "fraction",
        f"|plan - reference| fraction of music-covered cuts within {BEAT_TOLERANCE:.2f}s of "
        "a beat (only when the reference has a beat grid)"),
    "reference_mapped_fraction": MetricInfo(
        "info", "fraction",
        "share of reference video source time mapped to catalogued footage; selection and "
        "order metrics only see the mapped part"),
}

Intervals = dict[str, list[tuple[float, float]]]


# ------------------------------------------------------------------------- helpers


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(i for i in intervals if i[1] > i[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _length(intervals: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in intervals)


def _intersection(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Overlap length of two merged (sorted, disjoint) interval lists."""
    total, i, j = 0.0, 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def wasserstein_1d(a: list[float], b: list[float]) -> float | None:
    """W1 between two samples, as the mean gap between their quantile functions.

    Uses the empirical (step) quantile function on a fine midpoint grid, which converges to
    the exact W1 and keeps the implementation dependency-free.
    """
    if not a or not b:
        return None
    q = (np.arange(QUANTILE_GRID) + 0.5) / QUANTILE_GRID
    qa = np.quantile(np.asarray(a, dtype=float), q, method="inverted_cdf")
    qb = np.quantile(np.asarray(b, dtype=float), q, method="inverted_cdf")
    return float(np.mean(np.abs(qa - qb)))


def _rates(kinds: list[str]) -> dict[str, float]:
    counts = Counter(kinds)
    return {k: v / len(kinds) for k, v in counts.items()}


def _beat_fraction(cuts: list[float], beats: list[float],
                   covered: list[tuple[float, float]]) -> float | None:
    """Fraction of cuts inside music-covered ranges that land within tolerance of a beat."""
    if len(beats) < MIN_BEATS:
        return None
    inside = [c for c in cuts if any(a <= c <= b for a, b in covered)]
    if not inside:
        return None
    beat_arr = np.asarray(beats, dtype=float)
    dist = np.min(np.abs(np.asarray(inside)[:, None] - beat_arr[None, :]), axis=1)
    return float((dist <= BEAT_TOLERANCE).mean())


# ------------------------------------------------------------------------- plan side


def _plan_v1(plan: EditPlan) -> list[PlanClip]:
    return [c for c in plan.track_clips(Track.V1) if c.timeline_duration >= MIN_SHOT_SECONDS]


def _plan_intervals(plan: EditPlan) -> Intervals:
    out: Intervals = {}
    for c in plan.clips:
        if c.track in (Track.V1, Track.V2):
            out.setdefault(c.media_asset_id, []).append(
                (c.source_start_seconds, c.source_end_seconds))
    return {k: _merge(v) for k, v in out.items()}


def plan_music_beats(plan: EditPlan, features: dict[str, AudioFeatures]
                     ) -> tuple[list[float], list[tuple[float, float]]]:
    """Beat times of the plan's M1 clips projected onto the program timeline.

    ``features`` maps media asset id to its audio analysis. Returns (beats, covered ranges),
    mirroring ``music_beats_on_timeline`` for reference timelines.
    """
    beats: list[float] = []
    covered: list[tuple[float, float]] = []
    for c in plan.track_clips(Track.M1):
        covered.append((c.timeline_start_seconds, c.timeline_end_seconds))
        f = features.get(c.media_asset_id)
        if f is None:
            continue
        for b in f.beat_times:
            if c.source_start_seconds <= b <= c.source_end_seconds:
                beats.append(c.timeline_start_seconds + (b - c.source_start_seconds) / c.speed)
    return sorted(beats), covered


# ------------------------------------------------------------------------- reference side


@dataclass
class ReferenceView:
    """The parts of a reference timeline the metrics compare against."""

    program_duration: float
    v1: list[EditDecision]
    overlays: list[EditDecision]
    mapped_video: list[EditDecision]  # video decisions mapped with enough confidence
    video_source_seconds: float
    beats: list[float]
    music_covered: list[tuple[float, float]]

    @classmethod
    def from_context(cls, ctx: TimelineContext) -> ReferenceView:
        video = [d for d in ctx.decisions if d.track_kind == TrackKind.VIDEO
                 and not (d.mapping_method or "").startswith("generator")]
        beats, covered = music_beats_on_timeline(ctx)
        return cls(
            program_duration=ctx.program_duration,
            v1=[d for d in ctx.v1 if d.timeline_duration >= MIN_SHOT_SECONDS],
            overlays=ctx.overlays,
            mapped_video=[d for d in video if ctx.mapped(d) is not None],
            video_source_seconds=sum(max(0.0, d.source_duration) for d in video),
            beats=beats,
            music_covered=covered,
        )

    def intervals(self) -> Intervals:
        out: Intervals = {}
        for d in self.mapped_video:
            assert d.media_asset_id is not None  # guaranteed by mapped()
            out.setdefault(d.media_asset_id, []).append(
                (d.source_start_seconds, d.source_end_seconds))
        return {k: _merge(v) for k, v in out.items()}


# ------------------------------------------------------------------------- metrics


def duration_error_ratio(plan: EditPlan, ref: ReferenceView) -> float | None:
    if ref.program_duration <= 0:
        return None
    return abs(plan.program_duration - ref.program_duration) / ref.program_duration


def shot_duration_metrics(plan: EditPlan, ref: ReferenceView
                          ) -> tuple[float | None, float | None]:
    """(Wasserstein distance of log V1 durations, median plan / median reference)."""
    p = [c.timeline_duration for c in _plan_v1(plan)]
    r = [d.timeline_duration for d in ref.v1]
    if not p or not r:
        return None, None
    w = wasserstein_1d([math.log(x) for x in p], [math.log(x) for x in r])
    return w, float(np.median(p) / np.median(r))


def selection_metrics(plan: EditPlan, ref: ReferenceView
                      ) -> tuple[float | None, float | None, float | None]:
    """(precision, recall, F1) of source time per asset."""
    pi, ri = _plan_intervals(plan), ref.intervals()
    plan_total = sum(_length(v) for v in pi.values())
    ref_total = sum(_length(v) for v in ri.values())
    overlap = sum(_intersection(v, ri[k]) for k, v in pi.items() if k in ri)
    precision = overlap / plan_total if plan_total > 0 else None
    recall = overlap / ref_total if ref_total > 0 else None
    if precision is None or recall is None:
        return precision, recall, None
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def order_tau(plan: EditPlan, ref: ReferenceView) -> float | None:
    """Kendall tau over plan V1 clips matched to the reference V1 clip they overlap most."""
    mapped_ids = {d.id for d in ref.mapped_video}
    ref_v1 = [d for d in ref.v1 if d.id in mapped_ids]
    plan_pos: list[float] = []
    ref_pos: list[float] = []
    for i, clip in enumerate(_plan_v1(plan)):
        best, best_overlap = None, 0.0
        for d in ref_v1:
            if d.media_asset_id != clip.media_asset_id:
                continue
            ov = _overlap(clip.source_start_seconds, clip.source_end_seconds,
                          d.source_start_seconds, d.source_end_seconds)
            if ov > best_overlap:
                best, best_overlap = d, ov
        if best is not None:
            plan_pos.append(float(i))
            ref_pos.append(best.timeline_start_seconds)
    if len(plan_pos) < MIN_ORDER_MATCHES:
        return None
    return kendall_tau(plan_pos, ref_pos)


def transition_rate_l1(plan: EditPlan, ref: ReferenceView) -> float | None:
    p: list[str] = [c.transition_in.type for c in _plan_v1(plan)[1:]]
    r = [d.transition_in.type.value if d.transition_in else TransitionType.CUT.value
         for d in ref.v1[1:]]
    if not p or not r:
        return None
    pr, rr = _rates(p), _rates(r)
    return float(sum(abs(pr.get(k, 0.0) - rr.get(k, 0.0)) for k in set(pr) | set(rr)))


def overlay_rate_diff(plan: EditPlan, ref: ReferenceView) -> float | None:
    if plan.program_duration <= 0 or ref.program_duration <= 0:
        return None
    p = len(plan.track_clips(Track.V2)) / (plan.program_duration / 60.0)
    r = len(ref.overlays) / (ref.program_duration / 60.0)
    return abs(p - r)


def beat_alignment_diff(plan: EditPlan, ref: ReferenceView,
                        plan_beats: tuple[list[float], list[tuple[float, float]]] | None
                        ) -> float | None:
    """Only defined when both the reference and the plan have a usable beat grid."""
    ref_frac = _beat_fraction([d.timeline_start_seconds for d in ref.v1[1:]], ref.beats,
                              ref.music_covered)
    if ref_frac is None or plan_beats is None:
        return None
    plan_frac = _beat_fraction([c.timeline_start_seconds for c in _plan_v1(plan)[1:]],
                               plan_beats[0], plan_beats[1])
    return None if plan_frac is None else abs(plan_frac - ref_frac)


def reference_mapped_fraction(ref: ReferenceView) -> float | None:
    if ref.video_source_seconds <= 0:
        return None
    mapped = sum(max(0.0, d.source_duration) for d in ref.mapped_video)
    return mapped / ref.video_source_seconds


def compute_metrics(
    plan: EditPlan,
    reference: TimelineContext | ReferenceView,
    *,
    music_features: dict[str, AudioFeatures] | None = None,
) -> dict[str, float | None]:
    """All metrics in ``METRICS`` for one plan against one reference edit.

    ``music_features`` supplies beat analysis for the plan's music; when omitted, the
    reference context's own audio analysis is used (the harness gives the plan the same
    music the creator used).
    """
    ref = reference if isinstance(reference, ReferenceView) else \
        ReferenceView.from_context(reference)
    if music_features is None and isinstance(reference, TimelineContext):
        music_features = reference.audio
    plan_beats = plan_music_beats(plan, music_features or {}) \
        if plan.track_clips(Track.M1) else None
    wasserstein, median_ratio = shot_duration_metrics(plan, ref)
    precision, recall, f1 = selection_metrics(plan, ref)
    out: dict[str, float | None] = {
        "duration_error_ratio": duration_error_ratio(plan, ref),
        "shot_duration_wasserstein_log": wasserstein,
        "median_shot_ratio": median_ratio,
        "selection_precision": precision,
        "selection_recall": recall,
        "selection_f1": f1,
        "order_tau": order_tau(plan, ref),
        "transition_rate_l1": transition_rate_l1(plan, ref),
        "overlay_rate_diff": overlay_rate_diff(plan, ref),
        "beat_alignment_diff": beat_alignment_diff(plan, ref, plan_beats),
        "reference_mapped_fraction": reference_mapped_fraction(ref),
    }
    assert set(out) == set(METRICS)
    return {k: (None if v is None or not math.isfinite(v) else round(v, 6))
            for k, v in out.items()}


def comparable_value(name: str, value: float | None) -> float | None:
    """The value used for paired comparisons with the baseline.

    ``closer_to_1`` ratios become |ln ratio| (lower is better) so that overshooting and
    undershooting the creator's pacing count the same; other metrics are unchanged.
    """
    if value is None:
        return None
    if METRICS[name].direction == "closer_to_1":
        return abs(math.log(value)) if value > 0 else None
    return value


def comparison_direction(name: str) -> Direction:
    """Direction of ``comparable_value`` for a metric."""
    direction = METRICS[name].direction
    return "lower" if direction == "closer_to_1" else direction
