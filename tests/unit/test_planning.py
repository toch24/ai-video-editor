from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from ai_video_editor.domain.models import MediaRole, Transcript
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlannerInfo, PlanTransition, Track
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.errors import EditorError, PlanValidationError, ProviderError
from ai_video_editor.planning.providers.mock import MockProvider
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import load_plan_file, make_plan
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.style.profile_builder import build_profile
from tests.builders import Builder
from tests.unit.test_profile import BEATS, montage_projects, vlog_projects


def new_travel_footage(b: Builder, n: int = 10):
    proj = b.project("new-trip", ["travel"])
    clips = [b.asset(proj, f"N{i:03d}.mp4", 8.0, minutes=i) for i in range(n)]
    for c in clips:
        b.shots(c, [0, 8], motion=0.04)
    song = b.asset(proj, "track.mp3", 90.0, role=MediaRole.MUSIC, beats=BEATS[:180])
    return proj, clips, song


def test_music_driven_plan_cuts_on_beats_in_capture_order(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b)
    build_profile(ws, "me", scope_tags=["travel"])
    proj, clips, song = new_travel_footage(b)
    result = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=12.0,
                                       music_asset_ids=[song.id]))
    plan = result.plan
    assert result.validation.ok
    assert plan.driver == EditDriver.MUSIC and plan.ordering == Ordering.CHRONOLOGICAL
    v1 = plan.track_clips(Track.V1)
    assert abs(plan.program_duration - 12.0) <= plan.duration_tolerance_seconds
    for clip in v1[1:]:
        assert clip.timeline_start_seconds / 0.5 == pytest.approx(
            round(clip.timeline_start_seconds / 0.5), abs=1e-3)
    durations = [c.timeline_duration for c in v1[:-1]]
    assert np.median(durations) == pytest.approx(2.0, abs=0.51)  # learned 4 beats per shot
    order = [clips.index(next(a for a in clips if a.id == c.media_asset_id)) for c in v1]
    assert order == sorted(order)
    assert all(not c.use_source_audio for c in v1)  # footage muted under the music
    (music,) = plan.track_clips(Track.M1)
    assert music.media_asset_id == song.id
    assert music.timeline_end_seconds == pytest.approx(plan.program_duration, abs=1e-3)
    assert any("profile me v1" in n for n in plan.notes)
    assert result.json_path.exists()
    assert load_plan_file(result.json_path) == plan


def vlog_footage(b: Builder):
    proj = b.project("new-vlog", ["vlog"])
    speech = [(1.0 + 5 * i, 4.0 + 5 * i, f"Today topic {i} is about the market and food.")
              for i in range(8)]
    talk = b.asset(proj, "A100.mp4", 45.0, transcript=speech)
    b.shots(talk, [0, 15, 30, 45], speech_ratio=0.6)
    brolls = []
    for i, name in enumerate(["market_stalls.mp4", "street_food.mp4", "harbour.mp4"]):
        a = b.asset(proj, name, 12.0, minutes=10 + i, transcript=[])
        b.shots(a, [0, 6, 12], speech_ratio=0.0, motion=0.03 + 0.01 * i)
        brolls.append(a)
    return proj, talk, brolls, speech


def test_speech_driven_plan_keeps_sentences_and_covers_jump_cuts(ws) -> None:
    b = Builder(ws.repo)
    vlog_projects(b)
    build_profile(ws, "me-vlog", scope_tags=["vlog"])
    proj, talk, brolls, speech = vlog_footage(b)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=18.0,
                                     instructions="food market")).plan
    assert plan.driver == EditDriver.SPEECH
    v1 = plan.track_clips(Track.V1)
    assert all(c.media_asset_id == talk.id for c in v1)
    for clip in v1:
        for a, b_, _ in speech:
            # No cut lands strictly inside a sentence.
            assert not (a + 0.01 < clip.source_start_seconds < b_ - 0.01)
            assert not (a + 0.01 < clip.source_end_seconds < b_ - 0.01)
    # The creator starts 0.2 s before speech.
    starts = {round(c.source_start_seconds, 3) for c in v1}
    assert starts <= {round(a - 0.2, 3) for a, _, _ in speech}
    overlays = plan.track_clips(Track.V2)
    assert overlays and all(not o.use_source_audio for o in overlays)
    assert {o.media_asset_id for o in overlays} <= {a.id for a in brolls}
    assert abs(plan.program_duration - 18.0) <= plan.duration_tolerance_seconds


def test_generic_baseline_without_profile(ws) -> None:
    b = Builder(ws.repo)
    proj, _, _ = new_travel_footage(b)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=15.0,
                                     use_profile=False, music_asset_ids=[])).plan
    assert plan.planner.profile_id is None
    assert any("no creator profile" in n for n in plan.notes)
    assert any("[default]" in n for n in plan.notes)
    assert validate_plan(ws, plan).ok


def test_explicit_preferences_override(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b, n=1)
    profile = build_profile(ws, "me", scope_tags=["travel"])
    profile.explicit_preferences.aspect_ratio = "9:16"
    profile.explicit_preferences.target_duration_seconds = 10.0
    ws.repo.save(profile)
    proj, _, song = new_travel_footage(b)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, music_asset_ids=[song.id])).plan
    assert (plan.output.width, plan.output.height) == (1080, 1920)
    assert plan.target_duration_seconds == 10.0


def test_script_assembly_uses_best_take_in_script_order(ws, tmp_path: Path) -> None:
    b = Builder(ws.repo)
    proj = b.project("short-film", ["film"])
    lines = ["Where were you last night?", "I was at the lighthouse.",
             "Nobody goes to the lighthouse anymore."]
    # Shot out of order, two takes of the second line.
    plan_takes = [("sc2_t1.mov", lines[1], 100.0), ("sc2_t2.mov", lines[1], 400.0),
                  ("sc3_t1.mov", lines[2], 200.0), ("sc1_t1.mov", lines[0], 200.0)]
    ids = {}
    for i, (name, text, sharp) in enumerate(plan_takes):
        a = b.asset(proj, name, 5.0, minutes=i, transcript=[(0.5, 3.0, text)])
        b.shots(a, [0, 5], speech_ratio=0.5, sharpness=sharp)
        ids[name] = a.id
    script = tmp_path / "scene.fountain"
    script.write_text("INT. KITCHEN - NIGHT\n\nANNA\n" + lines[0] + "\n\nBEN\n(quietly)\n"
                      + lines[1] + "\n\nANNA\n" + lines[2] + "\n\nCUT TO:\n", encoding="utf-8")
    plan = make_plan(ws, PlanRequest(project_id=proj.id, script_path=str(script),
                                     target_duration_seconds=8.0, use_profile=False)).plan
    assert plan.ordering == Ordering.SCRIPT
    v1 = plan.track_clips(Track.V1)
    assert [c.media_asset_id for c in v1] == [ids["sc1_t1.mov"], ids["sc2_t2.mov"],
                                               ids["sc3_t1.mov"]]


def test_long_form_plan_is_bounded_and_fast(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("feature", ["film"])
    words = ["harbour", "engine", "letter", "winter", "garden", "station", "mirror", "candle",
             "river", "ticket", "violin", "lantern", "orchard", "bridge", "compass", "meadow",
             "anchor", "kettle", "satchel", "quarry"]
    for f in range(20):
        sentences = [(2.0 + 6 * i, 6.0 + 6 * i,
                      f"The {words[f]} and the {words[i]} matter in {words[(f + i) % 20]}.")
                     for i in range(15)]
        a = b.asset(proj, f"reel_{f:02d}.mov", 95.0, minutes=f * 3, transcript=sentences)
        b.shots(a, [0, 30, 60, 95], speech_ratio=0.6)
    started = time.perf_counter()
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=600.0,
                                     use_profile=False)).plan
    assert time.perf_counter() - started < 20
    assert abs(plan.program_duration - 600.0) <= plan.duration_tolerance_seconds
    files = {c.media_asset_id for c in plan.track_clips(Track.V1)}
    assert len(files) >= 15  # sections spread the selection across the material


def test_insufficient_material_reduces_target_with_warning(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("tiny")
    a = b.asset(proj, "only.mp4", 6.0)
    b.shots(a, [0, 3, 6])
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=120.0,
                                     use_profile=False)).plan
    assert plan.target_duration_seconds < 120.0
    assert any("target reduced" in w for w in plan.warnings)


def test_no_footage_is_a_clear_error(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("empty")
    with pytest.raises(EditorError, match="no usable footage"):
        make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=10))


# ---------------------------------------------------------------------- validation


def _manual_plan(project_id: str, clips: list[PlanClip], target: float) -> EditPlan:
    return EditPlan(id="plan_x", project_id=project_id, planner=PlannerInfo(name="t", version="1"),
                    driver=EditDriver.VISUAL, ordering=Ordering.FREE,
                    target_duration_seconds=target, duration_tolerance_seconds=0.1, clips=clips)


def test_validation_catches_unsafe_or_inconsistent_plans(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("v")
    a = b.asset(proj, "a.mp4", 5.0)
    music = b.asset(proj, "m.wav", 5.0, role=MediaRole.MUSIC)
    outside = b.asset(proj, "x.mp4", 5.0)
    outside.path = "/etc/x.mp4"
    ws.repo.save(outside)

    def clip(cid, start, end, at, **kw):
        return PlanClip(id=cid, media_asset_id=kw.pop("asset", a.id), source_start_seconds=start,
                        source_end_seconds=end, timeline_start_seconds=at, **kw)

    good = _manual_plan(proj.id, [clip("c1", 0, 2, 0), clip("c2", 2, 4, 2)], 4.0)
    assert validate_plan(ws, good).ok

    cases = {
        "gap": [clip("c1", 0, 2, 0), clip("c2", 2, 4, 2.5)],
        "overlaps": [clip("c1", 0, 2, 0), clip("c2", 2, 4, 1.5)],
        "exceeds": [clip("c1", 0, 2, 0), clip("c2", 3, 7, 2)],
        "does not exist": [clip("c1", 0, 4, 0, asset="asset_nope")],
        "outside the allowed roots": [clip("c1", 0, 4, 0, asset=outside.id)],
        "no video stream": [clip("c1", 0, 4, 0, asset=music.id)],
        "target": [clip("c1", 0, 3, 0)],
        "must start at 0": [clip("c1", 0, 4, 0.5)],
        "crossfade longer": [clip("c1", 0, 2, 0), clip("c2", 2, 4.5, 0,
                             transition_in=PlanTransition(type="crossfade",
                                                          duration_seconds=2.0))],
        "past the program end": [clip("c1", 0, 4, 0), clip("o1", 0, 2, 3, track=Track.V2)],
    }
    for expected, clips in cases.items():
        report = validate_plan(ws, _manual_plan(proj.id, clips, 4.0))
        assert any(expected in e for e in report.errors), (expected, report.errors)


def test_validation_respects_avoid_list(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b, n=1)
    profile = build_profile(ws, "me")
    profile.explicit_preferences.avoid_transitions = ["crossfade"]
    proj = b.project("w")
    a = b.asset(proj, "a.mp4", 5.0)
    plan = _manual_plan(proj.id, [
        PlanClip(id="c1", media_asset_id=a.id, source_start_seconds=0, source_end_seconds=2,
                 timeline_start_seconds=0),
        PlanClip(id="c2", media_asset_id=a.id, source_start_seconds=2, source_end_seconds=4.5,
                 timeline_start_seconds=1.5,
                 transition_in=PlanTransition(type="crossfade", duration_seconds=0.5)),
    ], 4.0)
    report = validate_plan(ws, plan, profile=profile)
    assert any("avoid list" in e for e in report.errors)


# ---------------------------------------------------------------------- LLM planner


def test_llm_planner_compiles_model_choices(ws) -> None:
    b = Builder(ws.repo)
    vlog_projects(b)
    build_profile(ws, "me-vlog", scope_tags=["vlog"])
    proj, _talk, _brolls, _speech = vlog_footage(b)

    def respond(system, prompt, schema, images):
        assert "creator_profile" in prompt and "/media/" not in prompt  # no paths sent
        import json
        data = json.loads(prompt.split("Data (JSON):\n", 1)[1])
        cands = data["candidates"]
        sp = [c["id"] for c in cands if c["kind"] == "speech"]
        vi = [c["id"] for c in cands if c["kind"] == "visual"]
        return {"clips": [
            {"candidate_id": sp[0], "rationale": "strong opener"},
            {"candidate_id": "made_up_id", "rationale": "hallucinated"},
            {"candidate_id": sp[2], "rationale": "market topic"},
            {"candidate_id": sp[3], "rationale": "food", "duration_seconds": 2.0},
            {"candidate_id": sp[5], "rationale": "close"},
            {"candidate_id": sp[6], "rationale": "close"},
            {"candidate_id": vi[0], "track": "V2", "overlay_at_seconds": 3.0,
             "duration_seconds": 2.0, "rationale": "cover the jump"},
        ]}

    provider = MockProvider(respond)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=18.0),
                     planner="llm", provider=provider).plan
    assert plan.planner.name == "llm" and plan.planner.provider == "mock"
    assert plan.planner.prompt_hash
    assert any("unknown candidate" in w for w in plan.warnings)
    assert len(plan.track_clips(Track.V2)) == 1
    assert len(provider.calls) == 1


def test_llm_planner_falls_back_on_provider_error(ws) -> None:
    b = Builder(ws.repo)
    proj, _, song = new_travel_footage(b)
    provider = MockProvider([ProviderError("offline")])
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=10.0,
                                     use_profile=False, music_asset_ids=[song.id]),
                     planner="llm", provider=provider).plan
    assert plan.planner.name == "baseline"
    assert any("LLM planner failed (offline)" in w for w in plan.warnings)


def test_llm_planner_retries_then_falls_back_on_invalid_plans(ws) -> None:
    b = Builder(ws.repo)
    proj, _, _ = new_travel_footage(b)
    bad = {"clips": [{"candidate_id": "nope", "rationale": "x"}]}
    provider = MockProvider([bad, bad])
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=10.0,
                                     use_profile=False, music_asset_ids=[]),
                     planner="llm", provider=provider).plan
    assert len(provider.calls) == 2
    assert "previous answer" in provider.calls[1]["prompt"]
    assert plan.planner.name == "baseline"


def test_llm_required_without_provider_is_an_error(ws) -> None:
    b = Builder(ws.repo)
    proj, _, _ = new_travel_footage(b)
    with pytest.raises(PlanValidationError):
        make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=10.0),
                  planner="llm")


def test_transcript_builder_is_used(ws) -> None:
    b = Builder(ws.repo)
    _proj, talk, _, _ = vlog_footage(b)
    assert ws.repo.list(Transcript, media_asset_id=talk.id)
