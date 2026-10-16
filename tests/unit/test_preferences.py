from __future__ import annotations

import math

import pytest

from ai_video_editor.domain.common import Provenance
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.domain.profile import Confidence, CreatorProfile
from ai_video_editor.errors import NotFoundError
from ai_video_editor.feedback.corrections import (
    RejectOp,
    ReplaceOp,
    TransitionOp,
    TrimOp,
    apply_corrections,
)
from ai_video_editor.feedback.preferences import (
    PRIOR_EVENTS,
    compute_adjustments,
    update_profile_from_feedback,
)
from ai_video_editor.planning.context import REJECTED_PENALTY, PlanningContext
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.style.profile_builder import build_profile
from tests.unit.test_corrections import make_plan_fixture


def test_one_trim_has_a_small_shrunk_effect_and_keeps_history(ws) -> None:
    v1 = build_profile(ws, "me")
    fx = make_plan_fixture(ws, profile_id=v1.id)
    # c003: 2.0 s -> 1.0 s, a ratio of 0.5.
    apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c003", source_end=1.0)])
    v2 = update_profile_from_feedback(ws, "me")

    scale = v2.adjustments.duration_scale
    assert scale is not None
    assert math.log(scale.value) == pytest.approx(math.log(0.5) * 1 / (1 + PRIOR_EVENTS),
                                                  abs=1e-4)
    assert abs(math.log(scale.value)) < abs(math.log(0.5)) / 5  # one correction is no rule
    assert scale.n == 1 and scale.sources == 1
    assert scale.provenance == Provenance.FEEDBACK and scale.confidence == Confidence.LOW
    assert v2.adjustments.events_used == 1 and v2.adjustments.notes

    # A new version linked to its parent; everything else is copied unchanged.
    assert (v2.version, v2.parent_profile_id) == (2, v1.id)
    assert v2.statistics == v1.statistics
    assert v2.explicit_preferences == v1.explicit_preferences
    assert v2.source_timeline_ids == v1.source_timeline_ids
    stored = {p.version: p for p in ws.repo.list(CreatorProfile, name="me")}
    assert set(stored) == {1, 2}
    assert stored[1].adjustments.duration_scale is None  # history untouched
    assert stored[2] == v2


def test_extreme_trim_is_bounded_and_many_trims_shrink_less(ws) -> None:
    v1 = build_profile(ws, "me")
    fx = make_plan_fixture(ws, profile_id=v1.id)
    apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c001", source_end=0.1)])
    one = update_profile_from_feedback(ws, "me").adjustments.duration_scale
    assert one is not None
    assert one.value == pytest.approx(math.exp(-math.log(3.0) / 6), abs=1e-4)  # 20x -> 3x cap

    # Ten consistent halving trims across two plans: shrink 10/15 of the median.
    fx2 = make_plan_fixture(ws, profile_id=v1.id, name="fb2")
    for f in (fx, fx2):
        apply_corrections(ws, f.plan, [
            TrimOp(op="trim", clip_id=cid, source_end=c.source_start_seconds
                   + c.source_duration / 2)
            for cid in ("c001", "c002", "c003", "c004", "c005")
            if (c := f.plan.clip(cid)) is not None and (f is fx2 or cid != "c001")
        ])
    many = update_profile_from_feedback(ws, "me").adjustments.duration_scale
    assert many is not None and many.n == 10 and many.sources == 2
    assert many.value == pytest.approx(math.exp(10 / 15 * math.log(0.5)), abs=1e-4)
    assert many.confidence == Confidence.LOW  # two plans never give more than low


def test_transition_bias_and_lineage(ws) -> None:
    v1 = build_profile(ws, "me")
    fx = make_plan_fixture(ws, profile_id=v1.id)
    apply_corrections(ws, fx.plan, [TransitionOp(op="transition", clip_id="c003",
                                                 type="crossfade", duration=0.4)])
    v2 = update_profile_from_feedback(ws, "me")
    bias = v2.adjustments.transition_bias["crossfade"]
    cuts = len(fx.plan.track_clips(Track.V1)) - 1
    assert bias.value == pytest.approx(round((1 / 6) * 1 / cuts, 4))
    assert "dip_to_black" not in v2.adjustments.transition_bias

    # Feedback on a plan made with v2 is added to v1's: the lineage is used, not just v2.
    fx2 = make_plan_fixture(ws, profile_id=v2.id, name="fb2")
    apply_corrections(ws, fx2.plan, [
        TransitionOp(op="transition", clip_id="c002", type="cut"),
        TransitionOp(op="transition", clip_id="c004", type="cut"),
    ])
    v3 = update_profile_from_feedback(ws, "me")
    assert v3.parent_profile_id == v2.id and v3.adjustments.events_used == 3
    crossfade = v3.adjustments.transition_bias["crossfade"]
    assert crossfade.n == 2 and crossfade.value == pytest.approx(0.0)  # +1 and -1
    dip = v3.adjustments.transition_bias["dip_to_black"]
    assert dip.value == pytest.approx(round(-(1 / 6) * 1 / (2 * cuts), 4))


def test_no_feedback_and_unknown_profile(ws) -> None:
    build_profile(ws, "me")
    adj = update_profile_from_feedback(ws, "me").adjustments
    assert adj.duration_scale is None and adj.transition_bias == {} and adj.events_used == 0
    assert compute_adjustments(ws, []).notes == ["no feedback events for this profile yet"]
    with pytest.raises(NotFoundError):
        update_profile_from_feedback(ws, "nobody")


def test_planning_uses_learned_adjustments_only_with_feedback_enabled(ws) -> None:
    v1 = build_profile(ws, "me")
    fx = make_plan_fixture(ws, profile_id=v1.id)
    apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c003", source_end=1.0)])
    v2 = update_profile_from_feedback(ws, "me")
    on = PlanningContext.build(ws, PlanRequest(project_id=fx.project.id, profile_id=v2.id))
    off = PlanningContext.build(ws, PlanRequest(project_id=fx.project.id, profile_id=v2.id,
                                                use_feedback=False))
    assert on.adjustments.duration_scale == v2.adjustments.duration_scale
    assert off.adjustments.duration_scale is None
    assert any(e.provenance == Provenance.FEEDBACK for e in on.examples)
    assert not any(e.provenance == Provenance.FEEDBACK for e in off.examples)


def test_next_plan_penalises_rejected_candidates(ws) -> None:
    fx = make_plan_fixture(ws)
    request = PlanRequest(project_id=fx.project.id, target_duration_seconds=8.0,
                          use_profile=False, music_asset_ids=[])
    first = make_plan(ws, request).plan
    rejected = first.track_clips(Track.V1)[1]
    assert rejected.candidate_id
    apply_corrections(ws, first, [RejectOp(op="reject", clip_id=rejected.id)])

    before = {c.id: c.score for c in PlanningContext.build(
        ws, request.model_copy(update={"use_feedback": False})).ranked}
    ctx = PlanningContext.build(ws, request)
    by_id = {c.id: c for c in ctx.ranked}
    cand = by_id[rejected.candidate_id]
    assert cand.score == pytest.approx(before[cand.id] * REJECTED_PENALTY)
    assert cand.explanation.endswith("rejected in an earlier revision")
    assert [c.score for c in ctx.ranked] == sorted((c.score for c in ctx.ranked), reverse=True)
    # Only that material is penalised: other candidates keep their scores.
    others = [c for c in ctx.ranked if c.media_asset_id != rejected.media_asset_id]
    assert all(c.score == pytest.approx(before[c.id]) for c in others)
    assert any("candidate(s) scored x0.3" in n for n in ctx.notes)

    second = make_plan(ws, request).plan
    assert any("rejected in an earlier revision" in n for n in second.notes)
    assert rejected.candidate_id not in {c.candidate_id for c in second.track_clips(Track.V1)}

    # use_feedback=False ignores the correction history completely.
    off = make_plan(ws, request.model_copy(update={"use_feedback": False})).plan
    assert not any("rejected in an earlier revision" in n for n in off.notes)


def test_replaced_out_clip_is_penalised_and_a_later_keep_lifts_it(ws) -> None:
    fx = make_plan_fixture(ws)
    replacement = f"vi_{fx.assets['F'].id}_1"
    revised, _, _ = apply_corrections(ws, fx.plan, [
        ReplaceOp(op="replace", clip_id="c003", candidate_id=replacement)])
    request = PlanRequest(project_id=fx.project.id, target_duration_seconds=6.0,
                          use_profile=False)
    c_shot = f"vi_{fx.assets['C'].id}_0"  # C 0-4 s overlaps the replaced-out C 0-2 s
    ctx = PlanningContext.build(ws, request)
    assert ctx.pool.by_id[c_shot].explanation.endswith("rejected in an earlier revision")
    assert not ctx.pool.by_id[replacement].explanation.endswith("earlier revision")

    # The user later re-adds that material: the newest decision wins.
    from ai_video_editor.feedback.corrections import AddOp

    apply_corrections(ws, revised, [AddOp(op="add", track="V1", asset_id=fx.assets["C"].id,
                                          source_start=0.5, source_end=1.5)])
    ctx = PlanningContext.build(ws, request)
    assert not ctx.pool.by_id[c_shot].explanation.endswith("earlier revision")
    assert all(p.project_id == fx.project.id for p in ws.repo.list(EditPlan))


def test_cli_profile_learn(ws, settings) -> None:
    from click.testing import CliRunner

    from ai_video_editor.cli import cli
    from ai_video_editor.cli_feedback import register

    register(cli)
    v1 = build_profile(ws, "me")
    fx = make_plan_fixture(ws, profile_id=v1.id)
    apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c003", source_end=1.0)])
    base = ["--data-dir", str(settings.data_dir), "--outputs-dir", str(settings.outputs_dir)]
    result = CliRunner().invoke(cli, [*base, "profile", "learn", "me"])
    assert result.exit_code == 0, result.output
    assert "profile me v2" in result.output and "shot length scale x0.891" in result.output
