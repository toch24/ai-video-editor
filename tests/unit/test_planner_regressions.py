"""Regression tests for planner duration fitting, long takes, scale and cutaway timing."""

from __future__ import annotations

import itertools
import json
import random
import time

import pytest

from ai_video_editor.domain.plan import Track
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.planning.baseline import picture_sequence, plan_baseline
from ai_video_editor.planning.context import PlanningContext
from ai_video_editor.planning.llm import LLMPlanner
from ai_video_editor.planning.providers.mock import MockProvider
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.planning.validation import validate_plan
from tests.builders import Builder

WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
         "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
         "sierra", "tango", "uniform", "victor", "whiskey", "xray"]


def interview_answers(b: Builder, n: int = 8):
    """``n`` files, each holding one distinct single-sentence 10 s answer."""
    proj = b.project("interviews")
    for k in range(n):
        a = b.asset(proj, f"int{k}.mov", 30.0, minutes=k,
                    transcript=[(5.0, 15.0, " ".join(WORDS[3 * k:3 * k + 3]))])
        b.shots(a, [0, 30.0], speech_ratio=0.9)
    return proj


@pytest.mark.parametrize("target", [40.0, 60.0])
def test_planner_speech_selection_lands_within_tolerance(ws, target: float) -> None:
    proj = interview_answers(Builder(ws.repo))
    # Strict duration is the default: an overshoot used to raise PlanValidationError.
    result = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=target,
                                       driver=EditDriver.SPEECH, use_profile=False))
    plan = result.plan
    assert result.validation.ok
    assert plan.target_duration_seconds == target
    assert abs(plan.program_duration - target) <= plan.duration_tolerance_seconds
    assert not any("usable material" in w for w in plan.warnings)


def test_planner_shortfall_is_not_blamed_on_material_when_material_exists(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("one-sentence")
    # Two 20 s single-sentence answers cannot make 30 s without cutting a sentence.
    for k in range(2):
        a = b.asset(proj, f"a{k}.mov", 30.0, minutes=k,
                    transcript=[(2.0, 22.0, " ".join(WORDS[5 * k:5 * k + 5]))])
        b.shots(a, [0, 30.0], speech_ratio=0.9)
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, target_duration_seconds=30.0,
                                                driver=EditDriver.SPEECH, use_profile=False))
    plan = plan_baseline(ctx)
    assert plan.target_duration_seconds < 30.0
    assert not any("only" in w and "usable material" in w for w in plan.warnings)
    assert any("target reduced" in w for w in plan.warnings)


def test_planner_long_takes_give_several_windows(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("gopro")
    for k in range(8):
        a = b.asset(proj, f"take{k}.mp4", 30.0, minutes=k, transcript=[])
        b.shots(a, [0, 30.0], speech_ratio=0.0)
    for ordering in (Ordering.CHRONOLOGICAL, Ordering.FREE):
        result = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=60.0,
                                           use_profile=False, ordering=ordering,
                                           use_music=False))
        plan = result.plan
        assert result.validation.ok, result.validation.errors
        assert plan.target_duration_seconds == 60.0
        assert abs(plan.program_duration - 60.0) <= plan.duration_tolerance_seconds
        assert not any("ran out" in w or "usable material" in w for w in plan.warnings)
        v1 = plan.track_clips(Track.V1)
        by_asset: dict[str, list[tuple[float, float]]] = {}
        for c in v1:
            by_asset.setdefault(c.media_asset_id, []).append(
                (c.source_start_seconds, c.source_end_seconds))
        assert len(by_asset) == 8  # every take still contributes
        for windows in by_asset.values():
            windows.sort()
            for (_, e1), (s2, _) in itertools.pairwise(windows):
                assert s2 >= e1  # windows from one take never repeat material
        if ordering == Ordering.CHRONOLOGICAL:
            keys = [(c.media_asset_id, c.source_start_seconds) for c in v1]
            order = {a: i for i, a in enumerate(dict.fromkeys(k[0] for k in keys))}
            assert keys == sorted(keys, key=lambda k: (order[k[0]], k[1]))


@pytest.mark.parametrize("ordering", [Ordering.CHRONOLOGICAL, Ordering.FREE])
def test_planner_picture_sequence_is_fast_at_feature_scale(ws, ordering: Ordering) -> None:
    b = Builder(ws.repo)
    proj = b.project("feature")
    for k in range(300):  # 3000 shots
        a = b.asset(proj, f"r{k:03d}.mov", 40.0, minutes=k, transcript=[])
        b.shots(a, [4.0 * i for i in range(11)], speech_ratio=0.0)
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, use_profile=False,
                                                target_duration_seconds=2100.0,
                                                ordering=ordering, use_music=False))
    assert len(ctx.ranked) == 3000
    warnings: list[str] = []
    started = time.perf_counter()
    out = picture_sequence(ctx, ctx.target, warnings)
    elapsed = time.perf_counter() - started
    assert len(out) >= 500  # about 600 slots
    assert sum(p.duration for p in out) == pytest.approx(2100.0, abs=ctx.tolerance)
    assert elapsed < 10.0, f"picture_sequence took {elapsed:.1f}s"


def clips_10s(b: Builder, n: int = 10):
    proj = b.project("clips")
    for k in range(n):
        a = b.asset(proj, f"c{k}.mov", 10.0, minutes=k, transcript=[])
        b.shots(a, [0, 10.0], speech_ratio=0.0)
    return proj


@pytest.mark.parametrize(("rate", "target"), [(0.4, 30.0), (1.0, 60.0)])
def test_planner_crossfades_do_not_shorten_baseline(ws, rate: float, target: float) -> None:
    proj = clips_10s(Builder(ws.repo), 20)
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, use_profile=False,
                                                target_duration_seconds=target, use_music=False))
    ctx.transition_rates = {"crossfade": rate}
    ctx.transition_seconds = {"crossfade": 0.5}
    plan = plan_baseline(ctx)
    assert any(c.transition_in.type == "crossfade" for c in plan.track_clips(Track.V1))
    assert plan.target_duration_seconds == target
    assert abs(plan.program_duration - target) <= plan.duration_tolerance_seconds
    assert not any("usable material" in w for w in plan.warnings)
    assert validate_plan(ws, plan).ok


def _all_candidates_at(seconds: float):
    def respond(system, prompt, schema, images):
        data = json.loads(prompt.split("Data (JSON):\n", 1)[1].split("\n\nYour previous")[0])
        return {"clips": [{"candidate_id": c["id"], "duration_seconds": seconds,
                           "rationale": "x"} for c in data["candidates"]]}
    return respond


def test_planner_llm_fits_duration_after_transitions(ws) -> None:
    proj = clips_10s(Builder(ws.repo))
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, target_duration_seconds=30.0,
                                                use_profile=False, use_music=False))
    ctx.transition_rates = {"crossfade": 0.4}
    ctx.transition_seconds = {"crossfade": 0.5}
    provider = MockProvider(_all_candidates_at(3.0))
    plan = LLMPlanner(provider).plan(ctx)
    assert plan.planner.name == "llm", plan.warnings
    assert len(provider.calls) == 1
    assert any(c.transition_in.type == "crossfade" for c in plan.track_clips(Track.V1))
    assert abs(plan.program_duration - 30.0) <= plan.duration_tolerance_seconds


def test_planner_llm_honours_non_strict_duration(ws) -> None:
    proj = interview_answers(Builder(ws.repo))
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, target_duration_seconds=30.0,
                                                driver=EditDriver.SPEECH, use_profile=False,
                                                strict_duration=False))
    ctx.transition_rates = {}

    def respond(system, prompt, schema, images):
        data = json.loads(prompt.split("Data (JSON):\n", 1)[1].split("\n\nYour previous")[0])
        return {"clips": [{"candidate_id": c["id"], "rationale": "x"}
                          for c in data["candidates"] if c["kind"] == "speech"][:5]}

    provider = MockProvider(respond)
    plan = LLMPlanner(provider).plan(ctx)
    assert plan.planner.name == "llm", plan.warnings
    assert plan.program_duration > 40.0  # five whole answers, kept as asked
    assert plan.target_duration_seconds == pytest.approx(plan.program_duration, abs=1e-3)


def test_planner_cutaways_cover_jump_cuts_after_crossfades(ws) -> None:
    b = Builder(ws.repo)
    r = random.Random(0)
    vocab = [f"w{i}x" for i in range(3000)]
    proj = b.project("talks")
    for k in range(6):
        segs = [(i * 20.0, i * 20.0 + 6.0, " ".join(r.choice(vocab) for _ in range(12)))
                for i in range(3)]
        a = b.asset(proj, f"i{k}.mov", 60.0, minutes=k, transcript=segs)
        b.shots(a, [0, 60.0], speech_ratio=0.8)
    for k in range(10):
        a = b.asset(proj, f"broll{k}.mov", 8.0, minutes=100 + k, transcript=[])
        b.shots(a, [0, 8.0], speech_ratio=0.0)
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, target_duration_seconds=200,
                                                driver=EditDriver.SPEECH, strict_duration=False,
                                                use_profile=False, use_music=False))
    ctx.transition_rates = {"crossfade": 1.0}
    ctx.transition_seconds = {"crossfade": 1.0}
    ctx.overlays_per_minute = 1.0
    ctx.cover_jump_cuts = True
    plan = plan_baseline(ctx)
    v1 = plan.track_clips(Track.V1)
    assert any(c.transition_in.type == "crossfade" for c in v1)
    jumps = [c.timeline_start_seconds for a, c in itertools.pairwise(v1)
             if a.media_asset_id == c.media_asset_id]
    covers = [c for c in plan.track_clips(Track.V2) if "jump cut" in (c.rationale or "")]
    assert len(covers) >= 3
    for c in covers:
        assert any(c.timeline_start_seconds <= j <= c.timeline_end_seconds for j in jumps), \
            (c.timeline_start_seconds, c.timeline_end_seconds, jumps)


def test_planner_llm_section_overlays_are_relative_to_their_section(ws) -> None:
    proj = clips_10s(Builder(ws.repo))
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, target_duration_seconds=30.0,
                                                use_profile=False, use_music=False,
                                                max_llm_candidates=5))
    ctx.transition_rates = {}

    def respond(system, prompt, schema, images):
        data = json.loads(prompt.split("Data (JSON):\n", 1)[1].split("\n\nYour previous")[0])
        cands = data["candidates"]
        clips = [{"candidate_id": c["id"], "duration_seconds": 3.0, "rationale": "x"}
                 for c in cands]
        clips.append({"candidate_id": cands[0]["id"], "track": "V2", "duration_seconds": 2.0,
                      "overlay_at_seconds": 1.0, "rationale": "cutaway"})
        return {"clips": clips}

    provider = MockProvider(respond)
    plan = LLMPlanner(provider).plan(ctx)
    assert plan.planner.name == "llm", plan.warnings
    assert len(provider.calls) == 2  # two sections
    v2 = sorted(c.timeline_start_seconds for c in plan.track_clips(Track.V2))
    assert v2 == pytest.approx([1.0, 16.0], abs=0.05)
