from __future__ import annotations

from pathlib import Path

import opentimelineio as otio
import pytest
from opentimelineio.opentime import RationalTime, TimeRange

from ai_video_editor.domain.common import Provenance
from ai_video_editor.domain.models import EditExample, FeedbackEvent, FeedbackType
from ai_video_editor.domain.plan import EditPlan, PlanClip, Track
from ai_video_editor.errors import TimelineImportError
from ai_video_editor.feedback.corrections import (
    MoveOp,
    RejectOp,
    ReplaceOp,
    SpeedOp,
    TransitionOp,
    TrimOp,
    apply_corrections,
)
from ai_video_editor.feedback.diff import (
    DiffKind,
    diff_plans,
    import_edited_timeline,
    longest_increasing_subsequence,
)
from ai_video_editor.timeline.export import export_plan
from tests.unit.test_corrections import make_plan_fixture


def kinds(diff, *, track: Track = Track.V1) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for e in diff.entries:
        if e.track == track:
            out.setdefault(e.kind.value, []).append(e.original_clip_id or e.revised_clip_id)
    return out


def test_lis_marks_only_truly_moved_items() -> None:
    assert longest_increasing_subsequence([0, 1, 2, 3]) == {0, 1, 2, 3}
    assert longest_increasing_subsequence([3, 0, 1, 2]) == {1, 2, 3}  # one clip moved
    assert len(longest_increasing_subsequence([0, 2, 1, 3])) == 3  # a swap: one flagged
    assert longest_increasing_subsequence([]) == set()


def test_unchanged_plan_is_all_keeps(ws) -> None:
    fx = make_plan_fixture(ws)
    diff = diff_plans(fx.plan, fx.plan.model_copy(deep=True))
    assert {e.kind for e in diff.entries} == {DiffKind.KEEP}
    assert len(diff.entries) == len(fx.plan.clips)
    assert all(e.matched_by == "clip_id" for e in diff.entries)
    assert diff.summary.startswith(f"{fx.plan.id} -> {fx.plan.id}: 7 kept")


def test_diff_classifies_every_correction(ws) -> None:
    fx = make_plan_fixture(ws)
    cand = f"vi_{fx.assets['F'].id}_1"
    revised, _, _ = apply_corrections(ws, fx.plan, [
        TrimOp(op="trim", clip_id="c001", source_start=0.4),
        ReplaceOp(op="replace", clip_id="c003", candidate_id=cand),
        TransitionOp(op="transition", clip_id="c002", type="cut"),
        SpeedOp(op="speed", clip_id="c005", speed=1.5),
        MoveOp(op="move", clip_id="c005", to_index=0),
        RejectOp(op="reject", clip_id="c006"),
    ], persist=False)
    diff = diff_plans(fx.plan, revised)
    v1 = kinds(diff)
    assert v1["trim"] == ["c001"]
    assert v1["replace"] == ["c003"]
    assert v1["transition"] == ["c002"]
    assert v1["speed"] == ["c005"]
    assert v1["reorder"] == ["c005"]  # only the moved clip, not its neighbours
    assert v1["keep"] == ["c004"]
    assert kinds(diff, track=Track.V2) == {"reject": ["c006"]}
    (replace,) = diff.of_kind(DiffKind.REPLACE)
    assert replace.revised_media_asset_id == fx.assets["F"].id
    assert (replace.original_index, replace.revised_index) == (2, 3)
    (trim,) = diff.of_kind(DiffKind.TRIM)[:1]
    assert "in +0.40s" in trim.detail
    assert diff.counts["reorder"] == 1 and diff.counts["reject"] == 1
    assert "c005 moved from position 4 to 0" in diff.summary


def test_swap_and_add_between_independent_plans_match_by_overlap(ws) -> None:
    fx = make_plan_fixture(ws)
    other = fx.plan.model_copy(deep=True)
    other.id = "plan_unrelated"  # not a revision: clip ids carry no meaning
    v1 = {c.id: c for c in other.track_clips(Track.V1)}
    # Swap c003/c004 and rename every clip so only source overlap can match them.
    order = [v1["c001"], v1["c002"], v1["c004"], v1["c003"], v1["c005"]]
    for i, c in enumerate(order):
        c.id = f"x{i}"
    order[2].transition_in = order[3].transition_in.model_copy()
    order[3].transition_in = order[2].transition_in.model_copy(update={"type": "cut",
                                                                       "duration_seconds": 0})
    extra = PlanClip(id="x9", media_asset_id=fx.assets["A"].id, source_start_seconds=5.0,
                     source_end_seconds=6.0, timeline_start_seconds=0)
    other.clips = [*order, extra, *(c for c in other.clips if c.track != Track.V1)]
    from ai_video_editor.feedback.corrections import relayout

    relayout(other, [*order, extra])
    diff = diff_plans(fx.plan, other)
    assert all(e.matched_by in (None, "overlap") for e in diff.entries)
    v1k = kinds(diff)
    assert len(v1k["reorder"]) == 1 and v1k["reorder"][0] in ("c003", "c004")
    assert v1k["add"] == ["x9"]
    assert "reject" not in v1k and "replace" not in v1k
    # A trimmed-away clip below the IoU threshold is a reject + add, i.e. a replace.
    shifted = fx.plan.model_copy(deep=True, update={"id": "plan_shift"})
    c = shifted.clip("c005")
    assert c is not None
    c.source_start_seconds, c.source_end_seconds = 5.0, 7.0  # E 2-4 -> E 5-7, IoU 0
    c.id = "y5"
    assert kinds(diff_plans(fx.plan, shifted))["replace"] == ["c005"]


def edit_exported(path: Path, out: Path, edit) -> Path:
    timeline = otio.adapters.read_from_file(str(path))
    edit(timeline)
    otio.adapters.write_to_file(timeline, str(out))
    return out


def clips_of(track) -> list:
    return [c for c in track if isinstance(c, otio.schema.Clip)]


def test_reimport_of_edited_otio_restores_crossfades_and_detects_changes(ws) -> None:
    fx = make_plan_fixture(ws)
    exported, warnings = export_plan(ws, fx.plan, "otio")
    assert not warnings
    fps = fx.plan.output.fps

    def edit(timeline) -> None:
        tracks = {t.name: t for t in timeline.tracks}
        for name in ("V1", "A1"):
            items = clips_of(tracks[name])
            # Ripple-delete c004 (its dip-to-black transition goes with it).
            idx = tracks[name].index(items[3])
            del tracks[name][idx]
            if isinstance(tracks[name][idx - 1], otio.schema.Transition):
                del tracks[name][idx - 1]
            # Trim c003's out-point by 12 frames.
            sr = items[2].source_range
            items[2].source_range = TimeRange(sr.start_time,
                                              sr.duration - RationalTime(12, fps))
        # Pull the cutaway 15 frames later.
        gap = tracks["V2"][0]
        gap.source_range = TimeRange(gap.source_range.start_time,
                                     gap.source_range.duration + RationalTime(15, fps))

    edited = edit_exported(exported, ws.output_path("exports", "edited.otio"), edit)
    result = import_edited_timeline(ws, fx.plan, edited, explanation="client notes")
    plan, diff = result.plan, result.diff

    assert plan.parent_plan_id == fx.plan.id and plan.planner.name == "nle_reimport"
    assert kinds(diff) == {"keep": ["c001", "c002", "c005"], "trim": ["c003"],
                           "reject": ["c004"]}
    assert all(e.matched_by == "clip_id" for e in diff.entries if e.original_clip_id
               and e.revised_clip_id)  # OTIO metadata survived
    (trim,) = [e for e in diff.of_kind(DiffKind.TRIM) if e.track == Track.V1]
    assert "out -0.40s" in trim.detail
    # Crossfade into c002 is back in the overlap model with its handles restored.
    c001, c002 = plan.clip("c001"), plan.clip("c002")
    assert c001 is not None and c002 is not None
    assert c002.transition_in.type == "crossfade"
    assert c002.transition_in.duration_seconds == pytest.approx(0.5, abs=1.01 / fps)
    assert c001.source_end_seconds == pytest.approx(2.0, abs=1.01 / fps)
    assert c002.source_start_seconds == pytest.approx(1.0, abs=1.01 / fps)
    assert c002.timeline_start_seconds == pytest.approx(
        c001.timeline_end_seconds - c002.transition_in.duration_seconds, abs=1e-3)
    expected_program = 9.5 - 2.0 - 0.4
    assert plan.program_duration == pytest.approx(expected_program, abs=2.01 / fps)
    c005 = plan.clip("c005")
    assert c005 is not None and c005.timeline_end_seconds == pytest.approx(
        plan.program_duration)
    overlay = plan.clip("c006")
    assert overlay is not None and overlay.timeline_start_seconds == pytest.approx(1.5)
    assert any("moved +0.50s on V2" in e.detail for e in diff.entries)
    music = plan.clip("c007")
    assert music is not None and music.track == Track.M1
    assert all(c.use_source_audio for c in plan.track_clips(Track.V1))
    assert c001.rationale == fx.plan.clip("c001").rationale  # provenance carried over

    # Events and examples are recorded like corrections, and nothing was overwritten.
    stored = ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)
    assert {e.id for e in stored} == {e.id for e in result.events}
    assert {e.source for e in stored} == {"nle_reimport"}
    assert all(e.explanation == "client notes" for e in stored)
    by_type = {e.event_type for e in stored}
    assert {FeedbackType.KEEP, FeedbackType.TRIM, FeedbackType.REJECT} <= by_type
    negatives = ws.repo.list(EditExample, selected=False)
    assert [x.media_asset_id for x in negatives] == [fx.assets["D"].id]
    assert all(x.provenance == Provenance.FEEDBACK for x in negatives)
    assert ws.repo.get(EditPlan, fx.plan.id) == fx.plan
    assert ws.repo.get(EditPlan, plan.id) == plan


def test_reimport_reports_unmapped_clips_and_handles_additions(ws) -> None:
    fx = make_plan_fixture(ws)
    exported, _ = export_plan(ws, fx.plan, "otio")

    def edit(timeline) -> None:
        v1 = next(t for t in timeline.tracks if t.name == "V1")
        unknown = otio.schema.Clip(
            name="mystery.mov",
            media_reference=otio.schema.ExternalReference(target_url="file:///elsewhere/m.mov"),
            source_range=TimeRange(RationalTime(0, 30), RationalTime(30, 30)))
        new = otio.schema.Clip(
            name="F.mp4",
            media_reference=otio.schema.ExternalReference(
                target_url="file:///media/F.mp4",
                available_range=TimeRange(RationalTime(0, 30), RationalTime(240, 30))),
            source_range=TimeRange(RationalTime(150, 30), RationalTime(45, 30)))
        v1.append(unknown)
        v1.append(new)

    edited = edit_exported(exported, ws.output_path("exports", "added.otio"), edit)
    result = import_edited_timeline(ws, fx.plan, edited)
    assert any("unmapped V1 clip 'mystery.mov'" in w for w in result.warnings)
    assert any("mystery.mov" in w for w in result.diff.warnings)
    assert kinds(result.diff)["add"] == ["r001"]
    added = result.plan.clip("r001")
    assert added is not None and added.media_asset_id == fx.assets["F"].id
    assert (added.source_start_seconds, added.source_end_seconds) == (5.0, 6.5)
    assert added.shot_id == f"shot_{fx.assets['F'].id}_1"
    assert result.plan.track_clips(Track.V1)[-1].id == "r001"
    assert "mystery.mov" in result.diff.summary


def test_reimport_without_usable_v1_is_an_error(ws) -> None:
    fx = make_plan_fixture(ws)
    exported, _ = export_plan(ws, fx.plan, "otio")

    def edit(timeline) -> None:
        for t in timeline.tracks:
            if t.name == "V1":
                for c in clips_of(t):
                    c.media_reference = otio.schema.ExternalReference(
                        target_url="file:///elsewhere/x.mov")
                    c.name = "x.mov"

    edited = edit_exported(exported, ws.output_path("exports", "broken.otio"), edit)
    with pytest.raises(TimelineImportError, match="no mappable clips"):
        import_edited_timeline(ws, fx.plan, edited)
    assert ws.repo.list(FeedbackEvent) == []


def test_reimport_of_edl_uses_plan_rate_and_keeps_music(ws) -> None:
    fx = make_plan_fixture(ws)
    # Cuts only here; dissolves and dips are covered by the test below.
    cuts, _, _ = apply_corrections(ws, fx.plan, [
        TransitionOp(op="transition", clip_id="c002", type="cut"),
        TransitionOp(op="transition", clip_id="c004", type="cut")])
    exported, warnings = export_plan(ws, cuts, "edl")
    assert any("dropped" in w for w in warnings)  # EDL holds V1 only
    result = import_edited_timeline(ws, cuts, exported)  # no --rate: the plan's fps
    v1k = kinds(result.diff)
    assert set(v1k) == {"keep"}, result.diff.summary
    assert v1k["keep"] == ["c001", "c002", "c003", "c004", "c005"]
    assert any("no audio tracks; music kept" in w for w in result.warnings)
    assert kinds(result.diff, track=Track.M1) == {"keep": ["c007"]}
    assert kinds(result.diff, track=Track.V2) == {"reject": ["c006"]}  # lost in the EDL
    assert all(c.use_source_audio for c in result.plan.track_clips(Track.V1))


def test_untouched_edl_with_crossfade_and_dip_reimports_as_keeps(ws) -> None:
    fx = make_plan_fixture(ws)
    v1 = {c.id: c for c in fx.plan.track_clips(Track.V1)}
    assert v1["c002"].transition_in.type == "crossfade"
    assert v1["c004"].transition_in.type == "dip_to_black"
    exported, warnings = export_plan(ws, fx.plan, "edl")
    assert any("dip" in w for w in warnings)  # written as a dissolve, marked by a comment
    result = import_edited_timeline(ws, fx.plan, exported)
    assert kinds(result.diff) == {"keep": ["c001", "c002", "c003", "c004", "c005"]}, \
        result.diff.summary
    revised = {c.id: c for c in result.plan.track_clips(Track.V1)}
    assert revised["c004"].transition_in == v1["c004"].transition_in
    assert revised["c002"].transition_in.type == "crossfade"
    assert revised["c002"].transition_in.duration_seconds == pytest.approx(
        v1["c002"].transition_in.duration_seconds, abs=2 / fx.plan.output.fps)


def test_cli_import_timeline(ws, settings) -> None:
    from click.testing import CliRunner

    from ai_video_editor.cli import cli
    from ai_video_editor.cli_feedback import register

    register(cli)
    fx = make_plan_fixture(ws)
    exported, _ = export_plan(ws, fx.plan, "otio")

    def edit(timeline) -> None:
        for t in timeline.tracks:
            if t.name in ("V1", "A1"):
                del t[t.index(clips_of(t)[-1])]  # drop c005

    edited = edit_exported(exported, ws.output_path("exports", "cli.otio"), edit)
    base = ["--data-dir", str(settings.data_dir), "--outputs-dir", str(settings.outputs_dir)]
    result = CliRunner().invoke(cli, [*base, "feedback", "import-timeline", fx.plan.id,
                                      str(edited), "--note", "shorter"])
    assert result.exit_code == 0, result.output
    assert "1 removed" in result.output and "c005 removed" in result.output
    assert "saved revision" in result.output
    events = ws.repo.list(FeedbackEvent, edit_plan_id=fx.plan.id)
    assert any(e.event_type == FeedbackType.REJECT and e.clip_id == "c005" for e in events)
