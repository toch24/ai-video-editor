"""Round-3 cleanup: render limits in validation, indexed transcript lookups, relayout flag."""

from __future__ import annotations

import random
import time

import pytest

from ai_video_editor.domain.models import Transcript, TranscriptSegment
from ai_video_editor.feedback.corrections import relayout
from ai_video_editor.planning.validation import render_limit_errors, validate_plan
from tests.unit.test_corrections import make_plan_fixture


# object.__setattr__ bypasses assignment validation, like model_copy/model_construct do.
@pytest.mark.parametrize("change,needle", [
    (lambda p: setattr(p.output, "width", 8194), "output width"),
    (lambda p: object.__setattr__(p.output, "height", 8), "output height"),
    (lambda p: setattr(p.output, "fps", 500.0), "output fps"),
    (lambda p: setattr(p.output, "loudness_target_lufs", 3.0), "loudness target"),
    (lambda p: setattr(p, "music_duck_db", 6.0), "music duck"),
    (lambda p: setattr(p.clips[0], "gain_db", 40.0), "clip c001: gain"),
    (lambda p: object.__setattr__(p.clips[0], "fade_in_seconds", -1.0), "clip c001: fade in"),
    (lambda p: object.__setattr__(p.output, "fade_out_seconds", -0.5), "output fade out"),
])
def test_validate_plan_reports_render_limits(ws, change, needle) -> None:
    plan = make_plan_fixture(ws).plan.model_copy(deep=True)
    assert render_limit_errors(plan) == []
    assert validate_plan(ws, plan).ok
    change(plan)
    assert any(needle in e for e in render_limit_errors(plan))
    report = validate_plan(ws, plan)
    assert not report.ok
    assert any(needle in e for e in report.errors)


def _naive_speech(tr: Transcript, start: float, end: float) -> float:
    total = 0.0
    for seg in tr.segments:
        overlap = min(end, seg.end) - max(start, seg.start)
        if overlap > 0:
            total += overlap
    return total


def _naive_text(tr: Transcript, start: float, end: float) -> str:
    parts = [seg.text.strip() for seg in tr.segments
             if min(end, seg.end) - max(start, seg.start) > 0.5 * max(seg.end - seg.start, 1e-6)]
    return " ".join(p for p in parts if p)


def _random_transcript(rng: random.Random, n: int, *, messy: bool) -> Transcript:
    segs, t = [], 0.0
    for i in range(n):
        t += rng.uniform(0, 2)
        dur = rng.uniform(0, 6 if messy else 3)
        segs.append(TranscriptSegment(start=t, end=t + dur, text=f" w{i} "))
        if not messy:
            t += dur
    if messy:
        rng.shuffle(segs)
    return Transcript(id="t1", media_asset_id="a", provider="x", segments=segs)


@pytest.mark.parametrize("messy", [False, True])
def test_transcript_lookups_match_the_naive_scan(messy: bool) -> None:
    rng = random.Random(7)
    for n in (0, 1, 5, 60):
        tr = _random_transcript(rng, n, messy=messy)
        for _ in range(200):
            a = rng.uniform(-2, 120)
            b = a + rng.uniform(-1, 15)
            assert tr.speech_seconds_between(a, b) == pytest.approx(_naive_speech(tr, a, b))
            assert tr.text_between(a, b) == _naive_text(tr, a, b)


def test_transcript_index_follows_segment_list_changes() -> None:
    tr = Transcript(id="t1", media_asset_id="a", provider="x",
                    segments=[TranscriptSegment(start=0, end=1, text="one")])
    assert tr.text_between(0, 10) == "one"
    tr.segments = [*tr.segments, TranscriptSegment(start=2, end=3, text="two")]
    assert tr.text_between(0, 10) == "one two"
    tr.segments.append(TranscriptSegment(start=4, end=5, text="three"))
    assert tr.text_between(0, 10) == "one two three"


def test_transcript_index_is_not_part_of_equality_or_serialisation() -> None:
    # The lookup cache is an implementation detail: a transcript that has answered a
    # query must still equal (and serialise like) an untouched copy.
    tr = Transcript(id="t1", media_asset_id="a", provider="x",
                    segments=[TranscriptSegment(start=0, end=1, text="one")])
    copy = tr.model_copy(deep=True)
    assert tr.text_between(0, 10) == "one"
    assert tr == copy and copy == tr
    assert tr.model_dump() == copy.model_dump()
    clone = tr.model_copy(deep=True)
    clone.segments[0] = TranscriptSegment(start=0, end=1, text="uno")
    assert clone != tr


def test_transcript_lookups_scale() -> None:
    n = 200_000
    tr = Transcript(id="t1", media_asset_id="a", provider="x", segments=[
        TranscriptSegment(start=i * 2.0, end=i * 2.0 + 1.5, text=f"s{i}") for i in range(n)])
    tr.text_between(0, 1)  # builds the index
    began = time.perf_counter()
    for i in range(0, n, 10):  # 20k lookups; a full scan each would be 4e9 comparisons
        tr.speech_seconds_between(i * 2.0, i * 2.0 + 10)
        tr.text_between(i * 2.0, i * 2.0 + 10)
    assert time.perf_counter() - began < 5.0


def test_relayout_clamp_flag_keeps_valid_long_dissolves(ws) -> None:
    fx = make_plan_fixture(ws)

    def run(clamp: bool):
        plan = fx.plan.model_copy(deep=True)
        v1 = plan.track_clips(plan.clips[0].track)
        v1[1].transition_in = v1[1].transition_in.model_copy(update={"duration_seconds": 1.4})
        relayout(plan, v1, clamp=clamp)
        return v1[1].transition_in.duration_seconds, v1[1].timeline_start_seconds

    assert run(True)[0] == pytest.approx(0.9)  # 0.45 x the 2 s neighbours
    assert run(False)[0] == pytest.approx(1.4)  # shorter than both clips: kept
