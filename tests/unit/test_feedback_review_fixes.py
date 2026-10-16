"""Regression tests for review findings in the feedback/evaluation group."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import (
    EditExample,
    FeedbackEvent,
    FeedbackType,
    ReferenceTimeline,
)
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.errors import EditorError, PlanValidationError
from ai_video_editor.evaluation import harness
from ai_video_editor.evaluation.harness import run_evaluation
from ai_video_editor.evaluation.rubric import record_rating
from ai_video_editor.feedback.corrections import (
    AddOp,
    KeepOp,
    TransitionOp,
    TrimOp,
    apply_corrections,
)
from ai_video_editor.feedback.preferences import compute_adjustments
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import load_plan_file, make_plan
from ai_video_editor.style.profile_builder import build_profile
from tests.builders import Builder
from tests.unit.test_corrections import make_plan_fixture
from tests.unit.test_profile import montage_projects


def invoke(settings, *args: str):
    from ai_video_editor.cli import cli
    base = ["--data-dir", str(settings.data_dir), "--outputs-dir", str(settings.outputs_dir)]
    return CliRunner().invoke(cli, [*base, *args])


# ------------------------------------------------------- integrity-duplicate-feedback-on-reapply


def test_reapplying_the_same_corrections_records_feedback_once(ws) -> None:
    fx = make_plan_fixture(ws)
    ops = [TrimOp(op="trim", clip_id="c003", source_start=0.0, source_end=1.0)]
    one, events1, _ = apply_corrections(ws, fx.plan, ops)
    two, events2, warn2 = apply_corrections(ws, fx.plan, ops)

    assert two.id == one.id
    assert [e.id for e in events2] == [e.id for e in events1]
    assert any("already applied" in w for w in warn2)
    stored = ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)
    assert [e.event_type for e in stored] == [FeedbackType.TRIM]
    assert len(ws.repo.list(EditExample, feedback_event_id=[e.id for e in stored])) == 1
    assert len(ws.repo.list(EditPlan, parent_plan_id=fx.plan.id)) == 1
    assert compute_adjustments(ws, stored).duration_scale.n == 1  # type: ignore[union-attr]

    # Different corrections of the same plan are still recorded.
    three, _, _ = apply_corrections(ws, fx.plan, [
        TrimOp(op="trim", clip_id="c003", source_start=0.0, source_end=1.5)])
    assert three.id != one.id
    assert len(ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)) == 2


# ------------------------------------------------ integrity-events-record-unapplied-transitions


def test_transition_dropped_by_relayout_is_not_recorded(ws) -> None:
    fx = make_plan_fixture(ws)
    revised, events, warnings = apply_corrections(ws, fx.plan, [
        TransitionOp(op="transition", clip_id="c001", type="crossfade", duration=0.5),
        KeepOp(op="keep", clip_id="c003")])
    c001 = revised.clip("c001")
    assert c001 is not None and c001.transition_in.type == "cut"
    assert [e.event_type for e in events] == [FeedbackType.KEEP]
    stored = ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)
    assert FeedbackType.TRANSITION not in {e.event_type for e in stored}
    assert any("not recorded" in w for w in warnings)


def test_events_describe_the_final_clip(ws) -> None:
    fx = make_plan_fixture(ws)
    revised, events, _ = apply_corrections(ws, fx.plan, [
        KeepOp(op="keep", clip_id="c003"),
        # Clamped by relayout to 0.45 x the 2 s neighbours.
        TransitionOp(op="transition", clip_id="c003", type="crossfade", duration=1.5),
        TrimOp(op="trim", clip_id="c003", source_end=1.8),
        # Starts after the new program end, so relayout removes it.
        AddOp(op="add", track="V2", asset_id=fx.assets["A"].id, source_start=0.0,
              source_end=0.5, at_seconds=9.4),
    ])
    assert revised.clip("r001") is None
    by_type = {e.event_type: e for e in events}
    assert FeedbackType.ADD not in by_type
    final = revised.clip("c003")
    assert final is not None
    for kind in (FeedbackType.KEEP, FeedbackType.TRANSITION, FeedbackType.TRIM):
        decision = by_type[kind].revised_decision
        assert decision is not None
        assert decision["source_end_seconds"] == 1.8
        assert decision["transition_in"] == final.transition_in.model_dump(mode="json")
        assert decision["timeline_start_seconds"] == final.timeline_start_seconds
    assert final.transition_in.duration_seconds < 1.5


# --------------------------------------------------------- integrity-rating-condition-mislabel


def test_ratings_label_what_the_plan_actually_used(ws) -> None:
    montage_projects(Builder(ws.repo), 1)
    project_id = ws.repo.list(ReferenceTimeline)[0].project_id
    plain = make_plan(ws, PlanRequest(project_id=project_id)).plan
    assert plain.planner.profile_id is None
    assert record_rating(ws, plain, {"pacing": 3}).condition == "baseline"

    profile = build_profile(ws, "me", scope_tags=["travel"])
    full = make_plan(ws, PlanRequest(project_id=project_id, profile_id=profile.id)).plan
    assert record_rating(ws, full, {"pacing": 3}).condition == "corrections"

    revised, _, _ = apply_corrections(ws, full, [
        TrimOp(op="trim", clip_id=full.track_clips(Track.V1)[0].id,
               source_end=full.track_clips(Track.V1)[0].source_end_seconds - 0.2)])
    assert record_rating(ws, revised, {"pacing": 3}).condition == "user_revision"


# ------------------------------------------------------------ integrity-eval-same-project-timelines


def test_leave_one_out_excludes_other_timelines_of_the_same_project(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b, 3)
    tls = sorted(ws.repo.list(ReferenceTimeline), key=lambda t: t.name)
    held = tls[0]
    # A second (social) cut of the held-out footage.
    original = held.model_copy(deep=True)
    sibling = original.model_copy(update={"id": new_id("tl"), "name": "montage0-short"})
    ws.repo.save(sibling)
    run = run_evaluation(ws, holdout_timeline_ids=[held.id], conditions=["statistics"])
    from ai_video_editor.domain.profile import CreatorProfile
    profile = ws.repo.get(CreatorProfile, run.profile_ids[held.id])
    assert sibling.id not in profile.source_timeline_ids
    assert held.id not in profile.source_timeline_ids
    assert len(profile.source_timeline_ids) == 2


# ---------------------------------------------------------- integrity-eval-rejection-penalty-leak


def test_every_condition_excludes_the_held_out_projects_feedback(ws, monkeypatch) -> None:
    montage_projects(Builder(ws.repo), 3)
    held = sorted(ws.repo.list(ReferenceTimeline), key=lambda t: t.name)[0]
    seen: list[PlanRequest] = []
    real = harness.make_plan

    def spy(ws_, request: PlanRequest, **kwargs):
        seen.append(request)
        return real(ws_, request, **kwargs)

    monkeypatch.setattr(harness, "make_plan", spy)
    run_evaluation(ws, holdout_timeline_ids=[held.id])
    assert len(seen) == len(harness.ALL_CONDITIONS)
    assert all(r.feedback_exclude_project_ids == [held.project_id] for r in seen)


def test_corrections_condition_ignores_rejections_on_the_held_out_project(ws) -> None:
    montage_projects(Builder(ws.repo), 3)
    held = sorted(ws.repo.list(ReferenceTimeline), key=lambda t: t.name)[0]
    # No profile at all: the creator rejected clips of a plain plan of the held-out footage.
    plan = make_plan(ws, PlanRequest(project_id=held.project_id)).plan
    for clip in plan.track_clips(Track.V1):
        ws.repo.save(FeedbackEvent(id=new_id("fb"), edit_plan_id=plan.id, profile_id=None,
                                   event_type=FeedbackType.REJECT, clip_id=clip.id,
                                   original_decision=clip.model_dump(mode="json")))
    marker = "were rejected in an earlier revision"
    # Control: everyday planning of this project does apply the penalty.
    again = make_plan(ws, PlanRequest(project_id=held.project_id)).plan
    assert any(marker in n for n in again.notes + again.warnings)

    run = run_evaluation(ws, holdout_timeline_ids=[held.id], conditions=["corrections"])
    record = run.records[0]
    assert record.edit_plan_id is not None, record.notes
    produced = ws.repo.get(EditPlan, record.edit_plan_id)
    assert not any(marker in n for n in produced.notes + produced.warnings)


# ------------------------------------------------------------------ integrity-plan-validate-crash


@pytest.mark.parametrize("text", ['{"id": "x"}', '{"id": "x", ', "[1, 2]", "\xff\xfe"])
def test_malformed_plan_file_is_a_clear_error(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(text.encode("latin-1"))
    with pytest.raises(PlanValidationError, match="invalid plan file") as info:
        load_plan_file(path)
    assert info.value.errors


def test_cli_plan_validate_reports_bad_file(ws, settings, tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"id": "x"}), encoding="utf-8")
    result = invoke(settings, "plan", "validate", str(path))
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), result.exception
    assert "invalid plan file" in result.output
    assert "error: project_id: Field required" in result.output


# ---------------------------------------------------------------- security-export-unvalidated-plan


def test_export_refuses_a_plan_that_does_not_validate(ws, settings, tmp_path: Path) -> None:
    fx = make_plan_fixture(ws)
    doc = fx.plan.model_dump(mode="json")
    doc["clips"][0]["media_asset_id"] = "asset_missing"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = invoke(settings, "export", str(path))
    assert isinstance(result.exception, EditorError), result.exception
    assert "asset_missing" in str(result.exception)


def test_export_refuses_a_path_like_plan_id(ws, settings, tmp_path: Path) -> None:
    fx = make_plan_fixture(ws)
    doc = fx.plan.model_dump(mode="json")
    escape = tmp_path / "escape"
    doc["id"] = f"../../../../../../..{escape}/x"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = invoke(settings, "export", str(path))
    assert isinstance(result.exception, EditorError), result.exception
    assert not escape.exists()


def test_cli_reapply_says_nothing_new_was_recorded(ws, settings) -> None:
    fx = make_plan_fixture(ws)
    args = ["plan", "edit", fx.plan.id, "--trim", "c003::1.5"]
    first = invoke(settings, *args)
    assert first.exit_code == 0, first.output
    assert "recorded 1 feedback event(s)" in first.output
    second = invoke(settings, *args)
    assert second.exit_code == 0, second.output
    assert "already applied" in second.output and "recorded" not in second.output.replace(
        "nothing new was recorded", "")
    assert len(ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)) == 1
