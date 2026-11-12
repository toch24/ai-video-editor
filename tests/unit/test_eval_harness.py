from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from ai_video_editor.domain.common import Provenance, new_id
from ai_video_editor.domain.models import (
    EditExample,
    FeedbackEvent,
    FeedbackType,
    MediaRole,
    Project,
    ReferenceTimeline,
)
from ai_video_editor.domain.plan import EditPlan
from ai_video_editor.domain.profile import CreatorProfile
from ai_video_editor.errors import EditorError
from ai_video_editor.evaluation import harness
from ai_video_editor.evaluation.harness import (
    ALL_CONDITIONS,
    EVAL_PROFILE_PREFIX,
    condition_of,
    default_corrections_source,
    render_report,
    run_evaluation,
    summarize,
)
from ai_video_editor.evaluation.metrics import METRICS
from ai_video_editor.evaluation.rubric import (
    RUBRIC,
    record_rating,
    rubric_markdown,
    summarize_ratings,
)
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.retrieval.candidates import load_examples
from ai_video_editor.storage.records import EvaluationRecord, RatingRecord
from ai_video_editor.style.profile_builder import build_profile
from tests.builders import Builder
from tests.unit.test_profile import montage_projects


def timelines(ws) -> list[ReferenceTimeline]:
    return sorted(ws.repo.list(ReferenceTimeline), key=lambda t: t.name)


@pytest.fixture
def three_edits(ws) -> list[ReferenceTimeline]:
    montage_projects(Builder(ws.repo), 3)
    return timelines(ws)


def test_all_conditions_leave_one_out(ws, three_edits) -> None:
    ids = [t.id for t in three_edits]
    run = run_evaluation(ws, holdout_timeline_ids=ids, run_id="r1")

    stored = ws.repo.list(EvaluationRecord, run_id="r1")
    assert len(stored) == len(run.records) == 3 * 4
    assert {(r.holdout_timeline_id, r.condition) for r in stored} == {
        (t, c) for t in ids for c in ALL_CONDITIONS}
    for record in stored:
        assert record.edit_plan_id is not None, record.notes
        plan = ws.repo.get(EditPlan, record.edit_plan_id)  # persisted for later rating
        assert condition_of(plan.planner.conditions) == record.condition
        assert set(record.metrics) == set(METRICS)
        f1 = record.metrics["selection_f1"]
        assert f1 is not None and 0.0 <= f1 <= 1.0
        holdout = ws.repo.get(ReferenceTimeline, record.holdout_timeline_id)
        assert plan.project_id == holdout.project_id
        if record.condition == "baseline":
            assert plan.planner.profile_id is None
        else:
            profile = ws.repo.get(CreatorProfile, plan.planner.profile_id or "")
            assert profile.name.startswith(EVAL_PROFILE_PREFIX)
            assert record.holdout_timeline_id not in profile.source_timeline_ids
        if record.condition == "corrections":
            assert any("no correction history" in n for n in record.notes)

    # Leave-one-out: each eval profile is built from exactly the other two edits.
    for tid in ids:
        profile = ws.repo.get(CreatorProfile, run.profile_ids[tid])
        assert tid not in profile.source_timeline_ids
        assert set(profile.source_timeline_ids) == set(ids) - {tid}
        assert profile.scope_tags == ["travel"]  # defaulted to the held-out project's tags
        # The held-out edit's own examples exist but never reach its profile's retrieval.
        assert ws.repo.list(EditExample, reference_timeline_id=tid)
        retrieved = load_examples(ws, profile)
        assert retrieved and tid not in {e.reference_timeline_id for e in retrieved}

    summary = run.summary()
    assert list(summary.conditions) == list(ALL_CONDITIONS)
    assert not any("insufficient data" in n for n in summary.notes)
    for cond, cs in summary.conditions.items():
        assert cs.attempted == cs.succeeded == 3
        f1 = cs.metrics["selection_f1"]
        assert f1.n == 3 and f1.mean is not None
        assert f1.ci_low is not None and f1.ci_high is not None
        assert f1.ci_low <= f1.mean <= f1.ci_high
        if cond == "baseline":
            assert cs.vs_baseline == {}
        else:
            paired = cs.vs_baseline["selection_f1"]
            assert paired.n == 3 and paired.ci_low is not None and paired.ci_high is not None
            assert "insufficient" not in paired.verdict
            assert "reference_mapped_fraction" not in cs.vs_baseline  # info only
    report = render_report(run.records, summary)
    assert "3 held-out edit(s)" in report
    assert "do not prove" in report
    assert "| selection_f1 |" in report


def test_small_samples_say_insufficient_data(ws, three_edits) -> None:
    run = run_evaluation(ws, holdout_timeline_ids=[t.id for t in three_edits[:2]],
                         conditions=["baseline", "statistics"])
    summary = run.summary()
    assert any("insufficient data (n=2)" in n for n in summary.notes)
    stats = summary.conditions["statistics"]
    f1 = stats.metrics["selection_f1"]
    assert f1.n == 2 and f1.mean is not None
    assert f1.ci_low is None and f1.note == "insufficient data (n=2)"
    paired = stats.vs_baseline["selection_f1"]
    assert paired.verdict == "insufficient data (n=2)" and paired.ci_low is None
    assert "insufficient data (n=2)" in render_report(run.records, summary)


def test_failure_in_one_condition_is_recorded_and_run_continues(ws, three_edits,
                                                                monkeypatch) -> None:
    real = harness.make_plan

    def flaky(ws_, request: PlanRequest, **kwargs):
        if request.use_examples and not request.use_feedback:
            raise EditorError("simulated planner crash")
        return real(ws_, request, **kwargs)

    monkeypatch.setattr(harness, "make_plan", flaky)
    ids = [t.id for t in three_edits] + ["tl_missing"]
    run = run_evaluation(ws, holdout_timeline_ids=ids, run_id="flaky")
    by = {(r.holdout_timeline_id, r.condition): r for r in run.records}
    for t in three_edits:
        failed = by[(t.id, "retrieval")]
        assert failed.edit_plan_id is None and failed.metrics == {}
        assert any("simulated planner crash" in n for n in failed.notes)
        for cond in ("baseline", "statistics", "corrections"):
            assert by[(t.id, cond)].edit_plan_id is not None
    for cond in ALL_CONDITIONS:
        missing = by[("tl_missing", cond)]
        assert missing.edit_plan_id is None
        assert any("not found" in n for n in missing.notes)
    assert len(ws.repo.list(EvaluationRecord, run_id="flaky")) == 16

    summary = summarize(run.records)
    assert summary.conditions["retrieval"].succeeded == 0
    assert summary.conditions["retrieval"].metrics["selection_f1"].n == 0
    assert summary.conditions["baseline"].succeeded == 3
    assert any("7 of 16 plan(s) failed or were skipped" in n for n in summary.notes)
    assert "simulated planner crash" in render_report(run.records, summary)


def test_rendered_only_reference_is_skipped(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("renders", ["film"])
    render = b.asset(proj, "final.mp4", 12.0, role=MediaRole.REFERENCE_RENDER)
    tl = b.timeline(proj, [{"asset": render, "src": t, "dur": 3.0} for t in (0, 3, 6)],
                    provenance=Provenance.RENDERED_OUTPUT, render_asset_id=render.id)
    run = run_evaluation(ws, holdout_timeline_ids=[tl.id], conditions=["baseline"])
    (record,) = run.records
    assert record.edit_plan_id is None
    assert any("rendered-only" in n for n in record.notes)


def test_corrections_condition_inherits_history_and_flags_leaks(ws, three_edits) -> None:
    me = build_profile(ws, "me", scope_tags=["travel"])
    leaky, clean = three_edits[0], three_edits[1]
    # The creator corrected a plan of the first held-out project.
    corrected = make_plan(ws, PlanRequest(project_id=leaky.project_id, profile_id=me.id)).plan
    ws.repo.save(FeedbackEvent(id=new_id("fb"), edit_plan_id=corrected.id, profile_id=me.id,
                               event_type=FeedbackType.KEEP))
    assert default_corrections_source(ws) == me

    run = run_evaluation(ws, holdout_timeline_ids=[leaky.id, clean.id],
                         conditions=["corrections"])
    by = {r.holdout_timeline_id: r for r in run.records}
    for tl in (leaky, clean):
        record = by[tl.id]
        assert record.edit_plan_id is not None, record.notes
        assert any("corrections from profile me v1" in n and "1 feedback event" in n
                   for n in record.notes)
        plan = ws.repo.get(EditPlan, record.edit_plan_id)
        variant = ws.repo.get(CreatorProfile, plan.planner.profile_id or "")
        assert variant.parent_profile_id == me.id  # correction lineage
        assert tl.id not in variant.source_timeline_ids  # statistics stay leave-one-out
    assert any("NOT leave-one-out" in n for n in by[leaky.id].notes)
    assert not any("NOT leave-one-out" in n for n in by[clean.id].notes)


def test_run_arguments_are_checked(ws, three_edits) -> None:
    ids = [three_edits[0].id]
    with pytest.raises(EditorError, match="unknown condition"):
        run_evaluation(ws, holdout_timeline_ids=ids, conditions=["genre-special"])
    with pytest.raises(EditorError, match="at least one"):
        run_evaluation(ws, holdout_timeline_ids=[])
    run_evaluation(ws, holdout_timeline_ids=ids, run_id="once", conditions=["baseline"])
    with pytest.raises(EditorError, match="already exists"):
        run_evaluation(ws, holdout_timeline_ids=ids, run_id="once", conditions=["baseline"])


def test_condition_names_from_plan_switches() -> None:
    assert condition_of({"use_profile": False, "use_examples": True,
                         "use_feedback": True}) == "baseline"
    assert condition_of({"use_profile": True, "use_examples": False,
                         "use_feedback": False}) == "statistics"
    assert condition_of({"use_profile": True, "use_examples": True,
                         "use_feedback": False}) == "retrieval"
    assert condition_of({}) == "corrections"  # an everyday plan uses everything
    assert condition_of({"use_profile": True, "use_examples": False,
                         "use_feedback": True}) == "custom"


# ------------------------------------------------------------------------- rubric


def test_rubric_sheet_and_ratings(ws, three_edits) -> None:
    run = run_evaluation(ws, holdout_timeline_ids=[t.id for t in three_edits],
                         conditions=["baseline", "statistics"])
    plans = {(r.holdout_timeline_id, r.condition): ws.repo.get(EditPlan, r.edit_plan_id or "")
             for r in run.records}
    sheet = rubric_markdown(next(iter(plans.values())))
    for dim in RUBRIC.values():
        assert dim.title in sheet
    assert "statistics" not in sheet and "baseline" not in sheet.lower()  # rated blind
    assert "ave eval rate" in sheet

    for (_, cond), plan in plans.items():
        score = 4 if cond == "statistics" else 2
        rec = record_rating(ws, plan, {k: score for k in RUBRIC if k != "music"},
                            corrections_needed=1 if cond == "statistics" else 5, rater="me")
        assert rec.condition == cond
    with pytest.raises(ValidationError, match="unknown rubric dimension"):
        record_rating(ws, plan, {"vibes": 3})
    with pytest.raises(ValidationError, match="1-5"):
        record_rating(ws, plan, {"pacing": 6})
    with pytest.raises(ValidationError):
        record_rating(ws, plan, {"pacing": 3}, corrections_needed=-1)

    summary = summarize_ratings(ws.repo.list(RatingRecord))
    assert list(summary) == ["baseline", "statistics"]
    stats = summary["statistics"]
    assert stats.ratings == stats.plans == 3 and stats.note is None
    assert stats.dimensions["pacing"].mean == 4.0 and stats.dimensions["pacing"].n == 3
    assert stats.dimensions["music"].n == 0 and stats.dimensions["music"].mean is None
    assert stats.corrections_needed.mean == 1.0
    assert summary["baseline"].corrections_needed.mean == 5.0

    one = summarize_ratings(ws.repo.list(RatingRecord)[:1])
    assert one["baseline"].note == "insufficient data (n=1)"


# ------------------------------------------------------------------------- CLI


def test_cli_eval_commands(ws, settings, three_edits) -> None:
    from ai_video_editor.cli import cli
    from ai_video_editor.cli_eval import register

    register(cli)
    base = ["--data-dir", str(settings.data_dir), "--outputs-dir", str(settings.outputs_dir)]
    runner = CliRunner()
    ids = [arg for t in three_edits for arg in ("--holdout", t.id)]

    result = runner.invoke(cli, [*base, "eval", "run", *ids, "--run-id", "cli1",
                                 "--condition", "baseline", "--condition", "statistics"])
    assert result.exit_code == 0, result.output
    assert "similarity-to-the-creator's-own-edit" in result.output
    report_path = Path(settings.outputs_dir) / "eval" / "cli1.md"
    assert report_path.exists()

    result = runner.invoke(cli, [*base, "eval", "report", "cli1", "--json"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["conditions"]["statistics"]["metrics"]["selection_f1"]["n"] == 3

    plan_id = ws.repo.list(EvaluationRecord, run_id="cli1")[0].edit_plan_id
    result = runner.invoke(cli, [*base, "eval", "rubric", plan_id])
    assert result.exit_code == 0, result.output
    assert (Path(settings.outputs_dir) / "plans" / f"{plan_id}.rubric.md").exists()
    assert (Path(settings.outputs_dir) / "plans" / f"{plan_id}.json").exists()

    result = runner.invoke(cli, [*base, "eval", "rate", plan_id, "--style", "4",
                                 "--clip-choice", "3", "--pacing", "4", "--coherence", "4",
                                 "--transitions", "4", "--corrections", "2", "--rater", "me"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(cli, [*base, "eval", "rate", plan_id, "--pacing", "9"])
    assert result.exit_code != 0
    result = runner.invoke(cli, [*base, "eval", "rate", plan_id])
    assert result.exit_code != 0  # no score given

    result = runner.invoke(cli, [*base, "eval", "ratings", "--json"])
    assert result.exit_code == 0, result.output
    ratings = json.loads(result.output)
    (cond,) = ratings
    assert ratings[cond]["dimensions"]["style"] == {"n": 1, "mean": 4.0}
    assert ratings[cond]["note"] == "insufficient data (n=1)"
    result = runner.invoke(cli, [*base, "eval", "ratings"])
    assert "Creator ratings by condition" in result.output

    result = runner.invoke(cli, [*base, "eval", "run", *ids, "--tag", "x", "--unscoped"])
    assert result.exit_code != 0


def test_cli_condition_choices_match_harness() -> None:
    from ai_video_editor.cli_eval import eval_run

    option = next(p for p in eval_run.params if p.name == "conditions")
    assert tuple(option.type.choices) == ALL_CONDITIONS  # type: ignore[attr-defined]


def test_projects_untouched_by_eval(ws, three_edits) -> None:
    before = [p.model_dump() for p in ws.repo.list(Project)]
    run_evaluation(ws, holdout_timeline_ids=[three_edits[0].id], conditions=["baseline"])
    assert [p.model_dump() for p in ws.repo.list(Project)] == before
