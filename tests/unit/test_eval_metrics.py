from __future__ import annotations

import math

import pytest

from ai_video_editor.domain.models import EditDecision, MediaRole, TrackKind
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlannerInfo, PlanTransition, Track
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.evaluation.metrics import (
    METRICS,
    comparable_value,
    compute_metrics,
    wasserstein_1d,
)
from ai_video_editor.style.statistics import TimelineContext, load_context
from tests.builders import Builder
from tests.unit.test_profile import BEATS

TRACKS = {(TrackKind.VIDEO, 1): Track.V1, (TrackKind.VIDEO, 2): Track.V2,
          (TrackKind.AUDIO, 1): Track.M1}


def make_plan(clips: list[PlanClip], project_id: str = "proj_x") -> EditPlan:
    return EditPlan(
        id="plan_test", project_id=project_id,
        planner=PlannerInfo(name="test", version="1"),
        driver=EditDriver.VISUAL, ordering=Ordering.FREE,
        target_duration_seconds=max([c.timeline_end_seconds for c in clips] + [1.0]),
        clips=clips,
    )


def clip(i: int, asset: str, src: float, dur: float, at: float, *, track: Track = Track.V1,
         trans: str = "cut") -> PlanClip:
    return PlanClip(id=f"c{i:03d}", track=track, media_asset_id=asset,
                    source_start_seconds=src, source_end_seconds=src + dur,
                    timeline_start_seconds=at,
                    transition_in=PlanTransition(type=trans,  # type: ignore[arg-type]
                                                 duration_seconds=0.0))


def plan_from_decisions(decisions: list[EditDecision], project_id: str) -> EditPlan:
    """A plan that reproduces the reference decisions exactly."""
    clips = []
    for i, d in enumerate(sorted(decisions, key=lambda d: d.timeline_start_seconds)):
        assert d.media_asset_id is not None
        clips.append(clip(i, d.media_asset_id, d.source_start_seconds, d.source_duration,
                          d.timeline_start_seconds, track=TRACKS[(d.track_kind, d.track_index)]))
    return make_plan(clips, project_id)


@pytest.fixture
def montage(ws) -> TimelineContext:
    """Beat-cut montage: 5 V1 shots on a 0.5 s beat grid, 2 cutaways, a music bed."""
    b = Builder(ws.repo)
    proj = b.project("m", ["any"])
    clips = [b.asset(proj, f"C{i}.mp4", 10.0, minutes=i) for i in range(5)]
    broll = b.asset(proj, "B.mp4", 10.0, minutes=9)
    song = b.asset(proj, "song.mp3", 60.0, role=MediaRole.MUSIC, beats=BEATS)
    durs = [2.0, 1.5, 2.0, 1.0, 2.5]
    tl = [{"asset": c, "src": 1.0, "dur": d} for c, d in zip(clips, durs, strict=True)]
    tl += [{"asset": broll, "src": 0.0, "dur": 1.0, "track": 2, "at": 1.0},
           {"asset": broll, "src": 5.0, "dur": 1.0, "track": 2, "at": 5.0},
           {"asset": song, "src": 0.0, "dur": sum(durs), "kind": TrackKind.AUDIO, "at": 0.0}]
    return load_context(ws, b.timeline(proj, tl))


def test_metric_registry_documents_direction() -> None:
    assert {"duration_error_ratio", "shot_duration_wasserstein_log", "median_shot_ratio",
            "selection_precision", "selection_recall", "selection_f1", "order_tau",
            "transition_rate_l1", "overlay_rate_diff", "beat_alignment_diff"} <= set(METRICS)
    assert all(m.direction in {"lower", "higher", "closer_to_1", "info"}
               for m in METRICS.values())


def test_identical_plan_scores_perfectly(montage: TimelineContext) -> None:
    plan = plan_from_decisions(montage.decisions, montage.project.id)
    m = compute_metrics(plan, montage)
    assert m["duration_error_ratio"] == 0.0
    assert m["shot_duration_wasserstein_log"] == pytest.approx(0.0, abs=1e-9)
    assert m["median_shot_ratio"] == pytest.approx(1.0)
    assert m["selection_precision"] == pytest.approx(1.0)
    assert m["selection_recall"] == pytest.approx(1.0)
    assert m["selection_f1"] == pytest.approx(1.0)
    assert m["order_tau"] == pytest.approx(1.0)
    assert m["transition_rate_l1"] == 0.0
    assert m["overlay_rate_diff"] == pytest.approx(0.0)
    assert m["beat_alignment_diff"] == pytest.approx(0.0)
    assert m["reference_mapped_fraction"] == pytest.approx(1.0)


def test_disjoint_selection_has_zero_f1_and_no_order(montage: TimelineContext) -> None:
    v1 = montage.v1
    assert v1[0].media_asset_id is not None
    # Same assets, but source ranges the creator never used (reference used 1.0-3.5).
    clips = [clip(i, d.media_asset_id or "", 6.0, d.timeline_duration, d.timeline_start_seconds)
             for i, d in enumerate(v1)]
    m = compute_metrics(make_plan(clips), montage)
    assert m["selection_precision"] == 0.0
    assert m["selection_recall"] == 0.0
    assert m["selection_f1"] == 0.0
    assert m["order_tau"] is None  # nothing matched by source overlap
    assert m["shot_duration_wasserstein_log"] == pytest.approx(0.0, abs=1e-9)  # pacing same


def test_partial_selection_precision_recall(montage: TimelineContext) -> None:
    first = montage.v1[0]  # 2.0 s of source
    assert first.media_asset_id is not None
    # 1 s inside the reference range, 1 s outside it.
    plan = make_plan([clip(0, first.media_asset_id, first.source_start_seconds + 1.0, 2.0, 0.0)])
    m = compute_metrics(plan, montage)
    ref_total = sum(d.source_duration for d in montage.decisions
                    if d.track_kind == TrackKind.VIDEO)
    assert m["selection_precision"] == pytest.approx(0.5)
    assert m["selection_recall"] == pytest.approx(1.0 / ref_total)
    p, r = 0.5, 1.0 / ref_total
    assert m["selection_f1"] == pytest.approx(2 * p * r / (p + r), rel=1e-4)


def test_reversed_order_gives_tau_minus_one(montage: TimelineContext) -> None:
    v1 = list(reversed(montage.v1))
    clips, at = [], 0.0
    for i, d in enumerate(v1):
        clips.append(clip(i, d.media_asset_id or "", d.source_start_seconds,
                          d.source_duration, at))
        at += d.timeline_duration
    m = compute_metrics(make_plan(clips), montage)
    assert m["order_tau"] == pytest.approx(-1.0)
    assert m["selection_f1"] == pytest.approx(
        2 * 1.0 * m["selection_recall"] / (1.0 + m["selection_recall"]))  # type: ignore[operator]


def test_shot_duration_distance_has_known_value(montage: TimelineContext) -> None:
    # Every shot twice as long as the creator's: W1 in log space is exactly ln 2.
    clips, at = [], 0.0
    for i, d in enumerate(montage.v1):
        clips.append(clip(i, d.media_asset_id or "", 0.0, 2 * d.timeline_duration, at))
        at += 2 * d.timeline_duration
    m = compute_metrics(make_plan(clips), montage)
    assert m["shot_duration_wasserstein_log"] == pytest.approx(math.log(2), abs=1e-6)
    assert m["median_shot_ratio"] == pytest.approx(2.0)
    assert m["duration_error_ratio"] == pytest.approx(1.0)
    assert comparable_value("median_shot_ratio", 2.0) == pytest.approx(math.log(2))
    assert comparable_value("median_shot_ratio", 0.5) == pytest.approx(math.log(2))


def test_wasserstein_matches_closed_form() -> None:
    assert wasserstein_1d([0.0, 1.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert wasserstein_1d([0.0, 0.0], [1.0, 3.0]) == pytest.approx(2.0)
    assert wasserstein_1d([], [1.0]) is None


def test_transition_overlay_and_beat_differences(montage: TimelineContext) -> None:
    v1 = montage.v1
    clips = []
    for i, d in enumerate(v1):
        # Half of the four transitions become crossfades; every cut moves off the beat.
        shift = 0.0 if i == 0 else 0.25
        clips.append(clip(i, d.media_asset_id or "", d.source_start_seconds, d.source_duration,
                          d.timeline_start_seconds + shift,
                          trans="crossfade" if i in (1, 2) else "cut"))
    music = next(d for d in montage.audio_decisions)
    clips.append(clip(99, music.media_asset_id or "", 0.0, 9.0, 0.0, track=Track.M1))
    m = compute_metrics(make_plan(clips), montage)
    assert m["transition_rate_l1"] == pytest.approx(1.0)  # {cut: 1} vs {cut: .5, xfade: .5}
    program_minutes = montage.program_duration / 60.0
    assert m["overlay_rate_diff"] == pytest.approx(2 / program_minutes, rel=1e-4)
    assert m["beat_alignment_diff"] == pytest.approx(1.0)  # creator on beat, plan never


def test_undefined_metrics_are_none_not_zero(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("u")
    a = b.asset(proj, "A.mp4", 10.0)
    # Two V1 clips, one of them unmapped; no music, no cutaways.
    ctx = load_context(ws, b.timeline(proj, [{"asset": a, "src": 0.0, "dur": 2.0},
                                             {"asset": None, "src": 0.0, "dur": 2.0}]))
    single = make_plan([clip(0, a.id, 0.0, 2.0, 0.0)])
    m = compute_metrics(single, ctx)
    assert m["order_tau"] is None  # fewer than 3 matched clips
    assert m["transition_rate_l1"] is None  # the plan has no cut at all
    assert m["beat_alignment_diff"] is None  # no beat grid in the reference
    assert m["reference_mapped_fraction"] == pytest.approx(0.5)
    assert m["selection_f1"] == pytest.approx(1.0 * 1.0)  # only the mapped half counts

    unmapped = load_context(ws, b.timeline(proj, [{"asset": None, "src": 0.0, "dur": 2.0}],
                                           name="unmapped"))
    m2 = compute_metrics(single, unmapped)
    assert m2["selection_recall"] is None and m2["selection_f1"] is None
    assert m2["selection_precision"] == 0.0
    assert m2["reference_mapped_fraction"] == 0.0

    empty = compute_metrics(make_plan([]), ctx)
    assert empty["selection_precision"] is None
    assert empty["shot_duration_wasserstein_log"] is None
    assert empty["median_shot_ratio"] is None
    assert empty["duration_error_ratio"] == pytest.approx(1.0)
