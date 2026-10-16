"""Plan -> FCP 7 XML -> edited 'in the NLE' -> re-import -> diff, feedback and revision."""

from __future__ import annotations

from pathlib import Path

import opentimelineio as otio
import pytest
from opentimelineio.opentime import RationalTime, TimeRange

from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import FeedbackEvent, FeedbackType, Project
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.feedback.diff import DiffKind, import_edited_timeline
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.timeline.export import export_plan
from tests.conftest import requires_ffmpeg
from tests.media_factory import COLORS, make_video

pytestmark = [requires_ffmpeg, pytest.mark.slow]
FPS = 25


@pytest.fixture
def planned(ws, media_dir: Path):
    for i in range(8):
        make_video(media_dir / f"clip{i}.mp4", [(COLORS[i], 3.0)], size=(160, 120), fps=FPS,
                   creation_time=f"2024-06-01T10:0{i}:00Z")
    proj = Project(id=new_id("proj"), name="nle", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "visual"])
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=15.0,
                                     use_profile=False, fps=FPS)).plan
    assert len(plan.track_clips(Track.V1)) >= 5, plan.clips
    assert all(c.transition_in.type == "cut" for c in plan.clips)
    return proj, plan


def _clips(track) -> list:
    return [c for c in track if isinstance(c, otio.schema.Clip)]


def test_fcp_xml_round_trip_detects_edits_and_builds_the_revision(ws, planned) -> None:
    proj, plan = planned
    exported, warnings = export_plan(ws, plan, "fcp_xml")
    assert exported.suffix == ".xml" and not warnings
    v1 = plan.track_clips(Track.V1)

    # "Edit in the NLE": ripple-delete clip 1, trim clip 2's in/out, swap clips 3 and 4,
    # always on V1 and its linked A1 sound.
    timeline = otio.adapters.read_from_file(str(exported), adapter_name="fcp_xml")
    video = [t for t in timeline.tracks if t.kind == otio.schema.TrackKind.Video]
    audio = [t for t in timeline.tracks if t.kind == otio.schema.TrackKind.Audio]
    head, tail = RationalTime(5, FPS), RationalTime(8, FPS)  # 0.2 s in, 0.32 s out
    for track in (video[0], audio[0]):
        items = _clips(track)
        assert len(items) == len(v1)
        removed, trimmed, a, b = items[1], items[2], items[3], items[4]
        sr = trimmed.source_range
        trimmed.source_range = TimeRange(sr.start_time + head, sr.duration - head - tail)
        ia, ib = track.index(a), track.index(b)
        track[ia], track[ib] = b.deepcopy(), a.deepcopy()
        del track[track.index(removed)]
    edited = ws.output_path("exports", "edited.xml")
    otio.adapters.write_to_file(timeline, str(edited), adapter_name="fcp_xml")

    result = import_edited_timeline(ws, plan, edited, explanation="first pass in the NLE")
    revised, diff = result.plan, result.diff
    assert not [w for w in result.warnings if "unmapped" in w], result.warnings

    by_kind = {k: [e.original_clip_id for e in diff.of_kind(k) if e.track == Track.V1]
               for k in DiffKind}
    assert by_kind[DiffKind.REJECT] == [v1[1].id]
    assert by_kind[DiffKind.TRIM] == [v1[2].id]
    assert len(by_kind[DiffKind.REORDER]) == 1  # a swap is one move, not two
    assert by_kind[DiffKind.REORDER][0] in (v1[3].id, v1[4].id)
    untouched = {c.id for i, c in enumerate(v1) if i not in (1, 2)}
    assert set(by_kind[DiffKind.KEEP]) | set(by_kind[DiffKind.REORDER]) == untouched
    assert not by_kind[DiffKind.ADD] and not by_kind[DiffKind.REPLACE]
    # FCP XML drops our metadata, but the ave_clip=plan/clip comment survives the NLE.
    assert f"ave_clip={plan.id}/" in edited.read_text()
    assert all(e.matched_by == "clip_id" for e in diff.entries if e.revised_clip_id
               and e.original_clip_id)

    # The plan's source points need not sit on frames; export snaps them, so allow one frame.
    frame = 1.0 / FPS
    (trim,) = diff.of_kind(DiffKind.TRIM)
    assert trim.original and trim.revised
    d_in = trim.revised["source_start_seconds"] - trim.original["source_start_seconds"]
    d_out = trim.revised["source_end_seconds"] - trim.original["source_end_seconds"]
    assert d_in == pytest.approx(0.2, abs=frame + 1e-3)
    assert d_out == pytest.approx(-0.32, abs=frame + 1e-3)

    # The revision: same clip ids, edited order, gapless V1 with the edited durations.
    order = [c.id for c in revised.track_clips(Track.V1)]
    expected = [v1[0].id, v1[2].id, v1[4].id, v1[3].id, *[c.id for c in v1[5:]]]
    assert order == expected
    t = 0.0
    for clip in revised.track_clips(Track.V1):
        source = plan.clip(clip.id)
        assert source is not None
        assert clip.timeline_start_seconds == pytest.approx(t, abs=1e-3)
        want = source.timeline_duration - (0.52 if clip.id == v1[2].id else 0.0)
        assert clip.timeline_duration == pytest.approx(want, abs=frame + 1e-3)
        assert clip.candidate_id == source.candidate_id  # provenance carried over
        assert clip.use_source_audio == source.use_source_audio
        t = clip.timeline_end_seconds
    removed_len = v1[1].timeline_duration + 0.52
    assert revised.program_duration == pytest.approx(plan.program_duration - removed_len,
                                                     abs=2 * frame + 1e-3)
    assert revised.parent_plan_id == plan.id and validate_plan(ws, revised).ok

    # Persisted: both plans, events with the NLE source, the original untouched.
    assert {p.id for p in ws.repo.list(EditPlan, project_id=proj.id)} == {plan.id, revised.id}
    assert ws.repo.get(EditPlan, plan.id) == plan
    events = ws.repo.list(FeedbackEvent, edit_plan_id=plan.id)
    assert {e.source for e in events} == {"nle_reimport"}
    types = [e.event_type for e in events]
    assert types.count(FeedbackType.REJECT) == 1 and types.count(FeedbackType.TRIM) == 1
    assert types.count(FeedbackType.REORDER) == 1
    assert all(e.revised_plan_id == revised.id for e in events)


def test_untouched_fcp_xml_with_transitions_reimports_as_all_keeps(ws, planned) -> None:
    from ai_video_editor.feedback.corrections import TransitionOp, apply_corrections

    _, plan = planned
    v1 = plan.track_clips(Track.V1)
    styled, _, _ = apply_corrections(ws, plan, [
        TransitionOp(op="transition", clip_id=v1[1].id, type="crossfade", duration=0.6),
        TransitionOp(op="transition", clip_id=v1[3].id, type="dip_to_black", duration=0.4),
    ])
    exported, _ = export_plan(ws, styled, "fcp_xml")
    result = import_edited_timeline(ws, styled, exported)

    assert {e.kind for e in result.diff.entries} == {DiffKind.KEEP}, result.diff.summary
    frame = 1.0 / FPS
    for clip in result.plan.track_clips(Track.V1):
        source = styled.clip(clip.id)
        assert source is not None
        assert clip.transition_in.type == source.transition_in.type
        assert clip.transition_in.duration_seconds == pytest.approx(
            source.transition_in.duration_seconds, abs=2 * frame + 1e-3)
        # Crossfade handles are restored: source ranges match the plan, not the NLE cut.
        assert clip.source_start_seconds == pytest.approx(source.source_start_seconds,
                                                          abs=frame + 1e-3)
        assert clip.source_end_seconds == pytest.approx(source.source_end_seconds,
                                                        abs=frame + 1e-3)
        assert clip.timeline_start_seconds == pytest.approx(source.timeline_start_seconds,
                                                            abs=2 * frame + 1e-3)
    assert result.plan.program_duration == pytest.approx(styled.program_duration,
                                                         abs=2 * frame + 1e-3)
