from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai_video_editor.domain.common import Provenance
from ai_video_editor.domain.models import (
    EditExample,
    FeedbackEvent,
    FeedbackType,
    MediaAsset,
    MediaRole,
    Project,
)
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlannerInfo, PlanTransition, Track
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.errors import EditorError, PlanValidationError
from ai_video_editor.feedback.corrections import (
    AddOp,
    CorrectionSet,
    KeepOp,
    MoveOp,
    RejectOp,
    ReplaceOp,
    SpeedOp,
    TransitionOp,
    TrimOp,
    apply_correction_set,
    apply_corrections,
    correction_template,
    parse_cli_ops,
)
from ai_video_editor.planning.service import load_plan_file, save_plan
from ai_video_editor.planning.validation import validate_plan
from tests.builders import Builder


@dataclass
class Fixture:
    project: Project
    assets: dict[str, MediaAsset]  # "A".."F", "music"
    plan: EditPlan


def make_plan_fixture(ws, *, profile_id: str | None = None, name: str = "fb") -> Fixture:
    """Five V1 clips (crossfade into c002, dip into c004), one cutaway, one music bed.

    V1: c001 A 0-2 @0 | c002 B 1-3 xfade 0.5 @1.5 | c003 C 0-2 @3.5 | c004 D 0-2 dip 0.3 @5.5
        | c005 E 2-4 @7.5  -> program 9.5 s.  V2: c006 F 0-1.5 @1.0.  M1: c007 music 0-9.5.
    """
    b = Builder(ws.repo)
    proj = b.project(name, ["any-tag"])
    assets = {}
    for i, key in enumerate("ABCDEF"):
        a = b.asset(proj, f"{key}.mp4", 8.0, minutes=i)
        b.shots(a, [0, 4, 8])
        assets[key] = a
    assets["music"] = b.asset(proj, "song.wav", 30.0, role=MediaRole.MUSIC,
                              beats=[0.5 * k for k in range(60)])

    def clip(cid, key, s, e, at, **kw) -> PlanClip:
        return PlanClip(id=cid, media_asset_id=assets[key].id, source_start_seconds=s,
                        source_end_seconds=e, timeline_start_seconds=at, **kw)

    plan = EditPlan(
        id=f"plan_{name}orig", project_id=proj.id,
        planner=PlannerInfo(name="baseline", version="1", profile_id=profile_id,
                            conditions={"use_profile": True}),
        driver=EditDriver.VISUAL, ordering=Ordering.CHRONOLOGICAL,
        target_duration_seconds=9.5, duration_tolerance_seconds=0.5,
        clips=[
            clip("c001", "A", 0.0, 2.0, 0.0),
            clip("c002", "B", 1.0, 3.0, 1.5,
                 transition_in=PlanTransition(type="crossfade", duration_seconds=0.5)),
            clip("c003", "C", 0.0, 2.0, 3.5),
            clip("c004", "D", 0.0, 2.0, 5.5,
                 transition_in=PlanTransition(type="dip_to_black", duration_seconds=0.3)),
            clip("c005", "E", 2.0, 4.0, 7.5),
            clip("c006", "F", 0.0, 1.5, 1.0, track=Track.V2, use_source_audio=False),
            clip("c007", "music", 0.0, 9.5, 0.0, track=Track.M1),
        ],
    )
    report = validate_plan(ws, plan)
    assert report.ok, report.errors
    save_plan(ws, plan)
    return Fixture(proj, assets, plan)


def v1_layout(plan: EditPlan) -> list[tuple[str, float, float]]:
    return [(c.id, round(c.timeline_start_seconds, 4), round(c.timeline_end_seconds, 4))
            for c in plan.track_clips(Track.V1)]


def test_reject_first_clip_turns_next_crossfade_into_cut_and_keeps_history(ws) -> None:
    fx = make_plan_fixture(ws)
    revised, events, warnings = apply_corrections(
        ws, fx.plan, [RejectOp(op="reject", clip_id="c001", note="weak opener")])

    assert v1_layout(revised) == [("c002", 0.0, 2.0), ("c003", 2.0, 4.0),
                                  ("c004", 4.0, 6.0), ("c005", 6.0, 8.0)]
    first = revised.clip("c002")
    assert first is not None and first.transition_in.type == "cut"
    assert any("c002: crossfade removed" in w for w in warnings)
    assert revised.program_duration == pytest.approx(8.0)
    # Secondary tracks stay inside the shorter program.
    music = revised.clip("c007")
    assert music is not None and music.timeline_end_seconds == pytest.approx(8.0)
    overlay = revised.clip("c006")
    assert overlay is not None and overlay.timeline_start_seconds == 1.0
    assert validate_plan(ws, revised).ok

    # A new revision, never an overwrite: both plans are in the catalog.
    assert revised.id != fx.plan.id and revised.parent_plan_id == fx.plan.id
    assert revised.planner.name == "revision"
    stored = {p.id: p for p in ws.repo.list(EditPlan, project_id=fx.project.id)}
    assert set(stored) == {fx.plan.id, revised.id}
    assert stored[fx.plan.id] == fx.plan
    assert stored[revised.id] == revised
    assert load_plan_file(ws.output_path("plans", f"{revised.id}.json")) == revised
    assert load_plan_file(ws.output_path("plans", f"{fx.plan.id}.json")) == fx.plan

    (event,) = events
    assert event.event_type == FeedbackType.REJECT and event.clip_id == "c001"
    assert event.original_decision is not None and event.revised_decision is None
    assert event.original_decision["order_index"] == 0
    assert event.explanation == "weak opener" and event.revised_plan_id == revised.id
    assert ws.repo.get(FeedbackEvent, event.id) == event
    (example,) = ws.repo.list(EditExample, feedback_event_id=event.id)
    assert example.selected is False and example.provenance == Provenance.FEEDBACK
    assert example.media_asset_id == fx.assets["A"].id and example.features


def test_move_keeps_transitions_with_their_clip(ws) -> None:
    fx = make_plan_fixture(ws)
    revised, events, _ = apply_corrections(ws, fx.plan, [MoveOp(op="move", clip_id="c002",
                                                               to_index=3)])
    # c001 | c003 | c004 (dip, no overlap) | c002 (crossfade 0.5 overlap) | c005
    assert v1_layout(revised) == [("c001", 0.0, 2.0), ("c003", 2.0, 4.0), ("c004", 4.0, 6.0),
                                  ("c002", 5.5, 7.5), ("c005", 7.5, 9.5)]
    c002 = revised.clip("c002")
    assert c002 is not None and c002.transition_in.type == "crossfade"
    (event,) = events
    assert event.event_type == FeedbackType.REORDER
    assert event.original_decision and event.original_decision["order_index"] == 1
    assert event.revised_decision and event.revised_decision["order_index"] == 3
    assert event.revised_decision["timeline_start_seconds"] == 5.5

    # Moving the crossfaded clip to the front drops its transition (first clip = cut).
    front, _, warnings = apply_corrections(ws, fx.plan, [MoveOp(op="move", clip_id="c002",
                                                                to_index=0)])
    assert [c[0] for c in v1_layout(front)] == ["c002", "c001", "c003", "c004", "c005"]
    assert front.track_clips(Track.V1)[0].transition_in.type == "cut"
    assert front.program_duration == pytest.approx(10.0)
    assert any("crossfade removed" in w for w in warnings)


def test_trim_transition_and_speed(ws) -> None:
    fx = make_plan_fixture(ws)
    revised, events, _ = apply_corrections(ws, fx.plan, [
        TrimOp(op="trim", clip_id="c003", source_start=0.5),
        TransitionOp(op="transition", clip_id="c003", type="crossfade", duration=0.4),
        SpeedOp(op="speed", clip_id="c005", speed=2.0),
    ])
    c003 = revised.clip("c003")
    assert c003 is not None
    assert (c003.source_start_seconds, c003.source_end_seconds) == (0.5, 2.0)
    assert c003.timeline_start_seconds == pytest.approx(3.5 - 0.4)
    c005 = revised.clip("c005")
    assert c005 is not None and c005.timeline_duration == pytest.approx(1.0)
    assert revised.program_duration == pytest.approx(9.5 - 0.5 - 0.4 - 1.0)
    assert [e.event_type for e in events] == [FeedbackType.TRIM, FeedbackType.TRANSITION,
                                              FeedbackType.SPEED]
    trim = events[0]
    assert trim.original_decision and trim.revised_decision
    assert trim.original_decision["source_start_seconds"] == 0.0
    assert trim.revised_decision["source_start_seconds"] == 0.5
    # Trimmed clips are positive examples; transitions/speed carry no selection signal.
    examples = ws.repo.list(EditExample, feedback_event_id=[e.id for e in events])
    assert [(x.feedback_event_id, x.selected) for x in examples] == [(trim.id, True)]


def test_trim_beyond_source_fails_validation_and_saves_nothing(ws) -> None:
    fx = make_plan_fixture(ws)
    with pytest.raises(PlanValidationError) as info:
        apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c003", source_end=12.0)])
    assert "c003" in str(info.value) and "exceeds C.mp4 duration 8.000s" in str(info.value)
    assert info.value.errors
    assert [p.id for p in ws.repo.list(EditPlan, project_id=fx.project.id)] == [fx.plan.id]
    assert ws.repo.list(FeedbackEvent) == []
    with pytest.raises(EditorError, match="source end must be after source start"):
        apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c003", source_start=3.0)])
    with pytest.raises(EditorError, match="no clip 'c099'"):
        apply_corrections(ws, fx.plan, [KeepOp(op="keep", clip_id="c099")])
    with pytest.raises(EditorError, match="only supported on V1"):
        apply_corrections(ws, fx.plan, [TransitionOp(op="transition", clip_id="c006",
                                                     type="crossfade")])


def test_replace_with_retrieval_candidate_keeps_slot_length(ws) -> None:
    fx = make_plan_fixture(ws)
    shot_id = f"shot_{fx.assets['F'].id}_1"  # F 4-8 s -> visual candidate 4.25-7.75 s
    cand = f"vi_{shot_id.removeprefix('shot_')}"
    revised, events, _ = apply_corrections(ws, fx.plan, [
        ReplaceOp(op="replace", clip_id="c003", candidate_id=cand, note="better angle")])
    c003 = revised.clip("c003")
    assert c003 is not None
    assert c003.media_asset_id == fx.assets["F"].id and c003.candidate_id == cand
    assert c003.shot_id == shot_id
    assert (c003.source_start_seconds, c003.source_end_seconds) == (4.25, 6.25)
    assert revised.program_duration == pytest.approx(fx.plan.program_duration)
    (event,) = events
    assert event.event_type == FeedbackType.REPLACE
    examples = ws.repo.list(EditExample, feedback_event_id=event.id)
    assert sorted((x.media_asset_id, x.selected) for x in examples) == sorted(
        [(fx.assets["C"].id, False), (fx.assets["F"].id, True)])
    with pytest.raises(EditorError, match="unknown candidate"):
        apply_corrections(ws, fx.plan, [ReplaceOp(op="replace", clip_id="c003",
                                                  candidate_id="vi_nope")])


def test_replaying_a_corrections_file_is_deterministic(ws, tmp_path: Path) -> None:
    fx = make_plan_fixture(ws)
    doc = {
        "plan_id": fx.plan.id,
        "explanation": "tighter middle",
        "operations": [
            {"op": "keep", "clip_id": "c001"},
            {"op": "trim", "clip_id": "c002", "source_end": 2.6},
            {"op": "add", "track": "V1", "asset_id": fx.assets["F"].id, "source_start": 5.0,
             "source_end": 6.5, "at_index": 2},
            {"op": "add", "track": "V2", "asset_id": fx.assets["A"].id, "source_start": 3.0,
             "source_end": 4.0, "at_seconds": 5.0},
            {"op": "move", "clip_id": "c005", "to_index": 1},
            {"op": "reject", "clip_id": "c004"},
            {"op": "approve"},
        ],
    }
    path = tmp_path / "corrections.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    corrections = CorrectionSet.load(path)
    one, events1, warn1 = apply_correction_set(ws, fx.plan, corrections)
    # Replaying (unsaved) gives the same clips and events; replaying for real is
    # idempotent and returns the stored revision instead of duplicating its feedback.
    two, events2, warn2 = apply_correction_set(ws, fx.plan, CorrectionSet.load(path),
                                               persist=False)
    same, events3, warn3 = apply_correction_set(ws, fx.plan, CorrectionSet.load(path))
    assert same.id == one.id and [e.id for e in events3] == [e.id for e in events1]
    assert any("already applied" in w for w in warn3)

    assert one.id != two.id
    assert [c.model_dump() for c in one.clips] == [c.model_dump() for c in two.clips]
    assert warn1 == warn2
    assert [c[0] for c in v1_layout(one)] == ["c001", "c005", "c002", "r001", "c003"]
    new_v2 = one.clip("r002")
    assert new_v2 is not None and new_v2.track == Track.V2
    assert new_v2.timeline_start_seconds == 5.0 and not new_v2.use_source_audio
    added = one.clip("r001")
    assert added is not None and added.shot_id == f"shot_{fx.assets['F'].id}_1"
    assert [e.event_type for e in events1] == [e.event_type for e in events2]
    assert [e.revised_decision for e in events1] == [e.revised_decision for e in events2]
    assert all(e.source == "corrections_file" for e in events1)
    assert all(e.explanation == "tighter middle" for e in events1)
    assert len(ws.repo.list(EditPlan, project_id=fx.project.id)) == 2
    assert len(ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)) == len(events1)
    assert ws.repo.get(EditPlan, fx.plan.id) == fx.plan

    # A revision of a revision gets the next free id, never a duplicate.
    again, _, _ = apply_corrections(ws, one, [AddOp(
        op="add", track="V1", asset_id=fx.assets["B"].id, source_start=5.0, source_end=6.0)])
    assert {"r001", "r002", "r003"} <= {c.id for c in again.clips}

    wrong = corrections.model_copy(update={"plan_id": "plan_other"})
    with pytest.raises(EditorError, match="corrections are for plan plan_other"):
        apply_correction_set(ws, fx.plan, wrong)


def test_corrections_file_errors_are_clear(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"plan_id": "p", "operations": [{"op": "explode"}]}))
    with pytest.raises(EditorError, match="invalid corrections file"):
        CorrectionSet.load(path)
    path.write_text("{not json")
    with pytest.raises(EditorError, match="invalid corrections file"):
        CorrectionSet.load(path)


def test_parse_cli_ops() -> None:
    ops = parse_cli_ops(reject=("c004",), keep=("c001",), trim=("c003:1.2:3.4", "c002::2.5"),
                        move=("c005:0",), replace=("c006:vi_x",),
                        transition=("c002:crossfade:0.4", "c003:cut"), speed=("c007:1.5",),
                        note="n")
    assert [o.op for o in ops] == ["keep", "reject", "trim", "trim", "replace", "transition",
                                   "transition", "speed", "move"]
    assert ops[3].source_start is None and ops[3].source_end == 2.5
    assert ops[5].duration == 0.4 and ops[6].type == "cut"
    assert all(o.note == "n" for o in ops)
    for bad in ({"trim": ("c003:1",)}, {"transition": ("c003:wipe",)},
                {"speed": ("c003:fast",)}, {"move": ("c003:-1",)}):
        kwargs = {k: () for k in ("reject", "keep", "trim", "move", "replace", "transition",
                                  "speed")} | bad
        with pytest.raises(EditorError):
            parse_cli_ops(note=None, **kwargs)


def test_template_is_valid_and_applies(ws) -> None:
    fx = make_plan_fixture(ws)
    doc = correction_template(fx.plan)
    corrections = CorrectionSet.model_validate(doc)
    assert {o.op for o in corrections.operations} >= {"keep", "trim", "transition", "move",
                                                      "reject"}
    revised, events, _ = apply_correction_set(ws, fx.plan, corrections)
    assert len(events) == len(corrections.operations)
    assert validate_plan(ws, revised).ok


@pytest.fixture
def cli_app():
    from ai_video_editor.cli import cli
    from ai_video_editor.cli_feedback import register

    register(cli)  # idempotent: the integrator also registers these commands
    return cli


def test_cli_edit_diff_template_apply_and_list(ws, cli_app, settings) -> None:
    fx = make_plan_fixture(ws)
    runner = CliRunner()
    base = ["--data-dir", str(settings.data_dir), "--outputs-dir", str(settings.outputs_dir)]

    result = runner.invoke(cli_app, [*base, "plan", "edit", fx.plan.id, "--reject", "c004",
                                     "--trim", "c003::1.5", "--note", "too long"])
    assert result.exit_code == 0, result.output
    assert "recorded 2 feedback event(s)" in result.output
    revised = next(p for p in ws.repo.list(EditPlan, project_id=fx.project.id)
                   if p.parent_plan_id == fx.plan.id)
    assert revised.id in result.output

    result = runner.invoke(cli_app, [*base, "plan", "diff", fx.plan.id, revised.id])
    assert result.exit_code == 0, result.output
    # c003 trimmed by the user; the music bed (c007) shortened by the ripple.
    assert "2 trimmed" in result.output and "1 removed" in result.output
    assert "c003 trimmed: in +0.00s, out -0.50s" in result.output
    assert "c004 removed" in result.output and "c007 trimmed" in result.output

    result = runner.invoke(cli_app, [*base, "feedback", "list", "--plan", fx.plan.id])
    assert result.exit_code == 0, result.output
    assert "reject" in result.output and "trim" in result.output

    result = runner.invoke(cli_app, [*base, "feedback", "template", fx.plan.id])
    assert result.exit_code == 0, result.output
    template = ws.output_path("plans", f"{fx.plan.id}.corrections.json")
    assert template.exists()
    result = runner.invoke(cli_app, [*base, "feedback", "template", fx.plan.id])
    assert result.exit_code != 0  # never overwrites silently

    result = runner.invoke(cli_app, [*base, "feedback", "apply", fx.plan.id, str(template)])
    assert result.exit_code == 0, result.output
    assert "saved revision" in result.output
    assert len(ws.repo.list(EditPlan, project_id=fx.project.id)) == 3

    result = runner.invoke(cli_app, [*base, "feedback", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.output)) == 2 + len(correction_template(fx.plan)["operations"])


def test_one_trim_event_records_durations(ws) -> None:
    fx = make_plan_fixture(ws)
    _, (event,), _ = apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c001",
                                                            source_end=1.0)])
    assert event.original_decision and event.revised_decision
    before = event.original_decision["source_end_seconds"] - \
        event.original_decision["source_start_seconds"]
    after = event.revised_decision["source_end_seconds"] - \
        event.revised_decision["source_start_seconds"]
    assert math.isclose(after / before, 0.5)
    assert event.context["project_id"] == fx.project.id
    assert event.context["position_norm"] == 0.0
