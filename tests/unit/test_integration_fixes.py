"""Regression tests for gaps found while integrating the review fixes."""

from __future__ import annotations

import json
import math

import pytest

from ai_video_editor.planning.context import PlanningContext
from ai_video_editor.planning.llm import LLMPlanner
from ai_video_editor.planning.providers.mock import MockProvider
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.validation import validate_plan
from tests.builders import Builder


def _clips(b: Builder, n: int = 10):
    proj = b.project("clips")
    for k in range(n):
        a = b.asset(proj, f"c{k}.mov", 10.0, minutes=k, transcript=[])
        b.shots(a, [0, 10.0], speech_ratio=0.0)
    return proj


@pytest.mark.parametrize("field,literal", [("duration_seconds", "NaN"),
                                           ("in_offset_seconds", "Infinity")])
def test_llm_non_finite_numbers_fall_back_instead_of_crashing(ws, field: str,
                                                              literal: str) -> None:
    proj = _clips(Builder(ws.repo))
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, target_duration_seconds=30.0,
                                                use_profile=False, use_music=False))

    def respond(system, prompt, schema, images):
        data = json.loads(prompt.split("Data (JSON):\n", 1)[1].split("\n\nYour previous")[0])
        clips = [{"candidate_id": c["id"], "duration_seconds": 3.0, "rationale": "x"}
                 for c in data["candidates"]]
        text = json.dumps({"clips": clips})
        # Bare NaN/Infinity is what a sloppy model server emits.
        return text.replace('"duration_seconds": 3.0',
                            f'"duration_seconds": 3.0, "{field}": {literal}', 1) \
            if field != "duration_seconds" else text.replace("3.0", literal, 1)

    plan = LLMPlanner(MockProvider(respond)).plan(ctx)
    assert all(math.isfinite(c.source_start_seconds) and math.isfinite(c.source_end_seconds)
               for c in plan.clips)
    assert validate_plan(ws, plan).ok


def test_llm_unvalidated_draft_with_nan_is_skipped(ws) -> None:
    from ai_video_editor.planning.llm import LLMClipChoice, LLMPlanDraft

    proj = _clips(Builder(ws.repo))
    ctx = PlanningContext.build(ws, PlanRequest(project_id=proj.id, target_duration_seconds=30.0,
                                                use_profile=False, use_music=False))

    def respond(system, prompt, schema, images):
        data = json.loads(prompt.split("Data (JSON):\n", 1)[1].split("\n\nYour previous")[0])
        ids = [c["id"] for c in data["candidates"]]
        bad = LLMClipChoice.model_construct(candidate_id=ids[0], track="V1",
                                            duration_seconds=float("nan"),
                                            in_offset_seconds=None, overlay_at_seconds=None,
                                            transition_in="cut", rationale="x",
                                            evidence_refs=[])
        good = [LLMClipChoice(candidate_id=i, duration_seconds=3.0, rationale="x")
                for i in ids[1:]]
        return LLMPlanDraft.model_construct(clips=[bad, *good], notes="")

    plan = LLMPlanner(MockProvider(respond)).plan(ctx)
    assert any("non-finite" in w for w in plan.warnings)
    assert validate_plan(ws, plan).ok


@pytest.mark.parametrize("flags", [{"trim": ("c001::nan",)}, {"speed": ("c001:inf",)},
                                   {"transition": ("c001:crossfade:nan",)}])
def test_cli_edit_flags_refuse_non_finite_numbers(flags: dict[str, tuple[str, ...]]) -> None:
    from ai_video_editor.errors import EditorError
    from ai_video_editor.feedback.corrections import parse_cli_ops

    args: dict[str, tuple[str, ...]] = {k: () for k in
                                        ("reject", "keep", "trim", "move", "replace",
                                         "transition", "speed")}
    args.update(flags)
    with pytest.raises(EditorError, match="invalid edit flag"):
        parse_cli_ops(**args, note=None)


def test_explicit_preferences_refuse_non_finite_numbers() -> None:
    from pydantic import ValidationError

    from ai_video_editor.domain.profile import ExplicitPreferences

    for field in ("target_duration_seconds", "fps", "loudness_target_lufs", "min_shot_seconds"):
        with pytest.raises(ValidationError):
            ExplicitPreferences.model_validate({field: float("nan")})


def _invoke(settings, *args: str):
    from click.testing import CliRunner

    from ai_video_editor.cli import cli
    base = ["--data-dir", str(settings.data_dir), "--outputs-dir", str(settings.outputs_dir)]
    return CliRunner().invoke(cli, [*base, *args])


def test_feedback_template_output_is_confined_to_the_outputs_dir(ws, settings, tmp_path) -> None:
    from tests.unit.test_corrections import make_plan_fixture

    fx = make_plan_fixture(ws)
    outside = tmp_path / "elsewhere" / "x.json"
    result = _invoke(settings, "feedback", "template", fx.plan.id, "--output", str(outside))
    assert result.exit_code != 0
    assert not outside.exists()
    catalog = settings.db_path
    result = _invoke(settings, "feedback", "template", fx.plan.id, "--output", str(catalog),
                     "--force")
    assert result.exit_code != 0
    inside = settings.outputs_dir / "notes" / "t.json"
    result = _invoke(settings, "feedback", "template", fx.plan.id, "--output", str(inside))
    assert result.exit_code == 0, result.output
    assert inside.exists()


@pytest.mark.parametrize("bad_id", ["../../escape", "a/b", "x y", ""])
def test_plan_ids_that_could_name_paths_are_refused(ws, bad_id: str) -> None:
    from ai_video_editor.errors import EditorError
    from ai_video_editor.timeline.export import export_plan
    from tests.unit.test_corrections import make_plan_fixture

    fx = make_plan_fixture(ws)
    assert validate_plan(ws, fx.plan).ok
    bad = fx.plan.model_copy(update={"id": bad_id})
    report = validate_plan(ws, bad)
    assert not report.ok and any("plan id" in e for e in report.errors)
    before = sorted(p for p in ws.settings.outputs_dir.parent.rglob("*"))
    with pytest.raises(EditorError):
        export_plan(ws, bad, "otio")
    assert sorted(p for p in ws.settings.outputs_dir.parent.rglob("*")) == before


def test_reimporting_the_same_nle_edit_records_feedback_once(ws) -> None:
    import opentimelineio as otio
    from opentimelineio.opentime import RationalTime, TimeRange

    from ai_video_editor.domain.models import FeedbackEvent
    from ai_video_editor.domain.plan import EditPlan
    from ai_video_editor.feedback.diff import import_edited_timeline
    from ai_video_editor.timeline.export import export_plan
    from tests.unit.test_corrections import make_plan_fixture

    fx = make_plan_fixture(ws)
    exported, _ = export_plan(ws, fx.plan, "otio")
    timeline = otio.adapters.read_from_file(str(exported))
    v1 = next(t for t in timeline.tracks if t.name == "V1")
    clip = [c for c in v1 if isinstance(c, otio.schema.Clip)][2]
    sr = clip.source_range
    clip.source_range = TimeRange(sr.start_time, sr.duration - RationalTime(12, fx.plan.output.fps))
    edited = ws.output_path("exports", "edited.otio")
    otio.adapters.write_to_file(timeline, str(edited))

    first = import_edited_timeline(ws, fx.plan, edited)
    second = import_edited_timeline(ws, fx.plan, edited)
    assert second.plan.id == first.plan.id
    assert any("already" in w for w in second.warnings)
    assert second.diff.revised_plan_id == first.plan.id and first.plan.id in second.diff.summary
    assert len(ws.repo.list(EditPlan, parent_plan_id=fx.plan.id)) == 1
    stored = ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)
    assert len(stored) == len(first.events)
