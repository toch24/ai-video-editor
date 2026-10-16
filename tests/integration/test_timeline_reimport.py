"""Timeline import edge cases: source timecode, hostile URLs, re-import identity, dissolves."""

from __future__ import annotations

from pathlib import Path

import opentimelineio as otio
import pytest
from opentimelineio.opentime import RationalTime, TimeRange

from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import (
    EditDecision,
    EditExample,
    MediaAsset,
    Project,
    ReferenceTimeline,
)
from ai_video_editor.domain.plan import (
    EditPlan,
    OutputSettings,
    PlanClip,
    PlannerInfo,
    PlanTransition,
    Track,
)
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.feedback.diff import DiffKind, import_edited_timeline
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.retrieval.candidates import load_examples
from ai_video_editor.style.profile_builder import build_profile
from ai_video_editor.timeline.export import export_plan
from ai_video_editor.timeline.importer import import_timeline
from tests.conftest import requires_ffmpeg
from tests.integration.test_export import hand_plan, lib  # noqa: F401 - fixture
from tests.media_factory import make_video

pytestmark = requires_ffmpeg
FPS = 25.0


@pytest.fixture
def small_tc(ws, media_dir: Path):
    """A file whose start timecode (1 s) is shorter than the file itself (6 s)."""
    make_video(media_dir / "tc.mp4", [("red", 3.0), ("blue", 3.0)], timecode="00:00:01:00")
    make_video(media_dir / "b.mp4", [("green", 6.0)])
    proj = Project(id=new_id("proj"), name="tc", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    assets = {a.filename: a for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    return proj, assets


def _plan(proj: Project, clips: list[PlanClip]) -> EditPlan:
    return EditPlan(
        id=new_id("plan"), project_id=proj.id, planner=PlannerInfo(name="hand", version="1"),
        driver=EditDriver.MUSIC, ordering=Ordering.CHRONOLOGICAL, target_duration_seconds=4.0,
        output=OutputSettings(fps=FPS), clips=clips)


def test_edl_source_timecode_is_relative_to_a_small_start_timecode(ws, small_tc) -> None:
    proj, assets = small_tc
    tc, b = assets["tc.mp4"], assets["b.mp4"]
    plan = _plan(proj, [
        PlanClip(id="c1", track=Track.V1, media_asset_id=tc.id, source_start_seconds=1.0,
                 source_end_seconds=3.0, timeline_start_seconds=0.0),
        PlanClip(id="c2", track=Track.V1, media_asset_id=b.id, source_start_seconds=2.0,
                 source_end_seconds=4.0, timeline_start_seconds=2.0),
    ])
    path, _ = export_plan(ws, plan, "edl")
    report = import_timeline(ws, proj, path, rate=FPS)
    first = min(report.decisions, key=lambda d: d.timeline_start_seconds)
    assert first.media_asset_id == tc.id
    # EDL source 00:00:02:00 is 1 s into a file that starts at 00:00:01:00.
    assert first.source_start_seconds == pytest.approx(1.0, abs=1e-3)
    assert "timecode" in (first.mapping_method or "")

    # The unedited round trip is all keeps, not a trim and a replace.
    result = import_edited_timeline(ws, plan, path, persist=False)
    assert {e.kind for e in result.diff.entries} == {DiffKind.KEEP}, result.diff.summary


def test_edl_zero_based_source_still_maps_when_timecode_does_not_fit(ws, small_tc,
                                                                      tmp_path: Path) -> None:
    """Some tools write file-relative source times; those must still map."""
    proj, assets = small_tc
    edl = tmp_path / "zero.edl"
    # 00:00:00:10 - 00:00:00:20: subtracting the 1 s start timecode would go negative.
    edl.write_text("TITLE: zero\n\n"
                   "001  TC       V     C        00:00:00:10 00:00:00:20 "
                   "00:00:00:00 00:00:00:10\n* FROM CLIP NAME: tc.mp4\n")
    report = import_timeline(ws, proj, edl, rate=FPS)
    (d,) = report.decisions
    assert d.media_asset_id == assets["tc.mp4"].id
    assert d.source_start_seconds == pytest.approx(0.4, abs=1e-3)


@pytest.mark.parametrize("url", ["~nosuchuser_ave/a.mov", "file:///tmp/a%00b.mov",
                                 "/tmp/a\x00b.mov"])
def test_hostile_media_urls_are_unmapped_not_crashes(ws, small_tc, tmp_path: Path,
                                                     url: str) -> None:
    proj, _ = small_tc
    timeline = otio.schema.Timeline(name="hostile")
    track = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    track.append(otio.schema.Clip(
        name="mystery", media_reference=otio.schema.ExternalReference(target_url=url),
        source_range=TimeRange(RationalTime(0, FPS), RationalTime(25, FPS))))
    timeline.tracks.append(track)
    path = tmp_path / "hostile.otio"
    otio.adapters.write_to_file(timeline, str(path))
    report = import_timeline(ws, proj, path)
    assert report.unmapped == ["mystery"]


def test_reimport_keeps_the_timeline_id_and_profile_examples(ws, lib) -> None:  # noqa: F811
    proj, assets = lib
    path, _ = export_plan(ws, hand_plan(proj, assets), "otio")
    first = import_timeline(ws, proj, path)
    profile = build_profile(ws, "creator")
    assert profile.source_timeline_ids == [first.timeline.id]
    before = load_examples(ws, profile)
    assert before

    second = import_timeline(ws, proj, path)
    assert second.timeline.id == first.timeline.id
    timelines = ws.repo.list(ReferenceTimeline, project_id=proj.id)
    assert [t.id for t in timelines] == [first.timeline.id]
    decisions = ws.repo.list(EditDecision, reference_timeline_id=first.timeline.id)
    assert {d.id for d in decisions} == {d.id for d in second.decisions}
    # The existing profile still finds this timeline's examples, built on the new decisions.
    after = load_examples(ws, profile)
    assert len(after) == len(before)
    current = {d.id for d in decisions}
    stored = ws.repo.list(EditExample, reference_timeline_id=first.timeline.id)
    assert all(e.edit_decision_id in current for e in stored if e.edit_decision_id)
    assert Path(second.timeline.raw_import_path).exists()


def _nle_dissolve_timeline(assets: dict[str, MediaAsset], path: Path) -> Path:
    """V1: b 1.2 s | 1.0 s cross dissolve centred on the cut | c 1.2 s | b 1.0 s."""
    def clip(name: str, src: float, dur: float) -> otio.schema.Clip:
        asset = assets[name]
        ref = otio.schema.ExternalReference(
            target_url=Path(asset.path).as_uri(),
            available_range=TimeRange(RationalTime(0, FPS),
                                      RationalTime(round((asset.duration_seconds or 0) * FPS),
                                                   FPS)))
        return otio.schema.Clip(name=name, media_reference=ref, source_range=TimeRange(
            RationalTime(round(src * FPS), FPS), RationalTime(round(dur * FPS), FPS)))

    timeline = otio.schema.Timeline(name="nle")
    v1 = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    v1.append(clip("b.mp4", 1.0, 1.2))
    v1.append(otio.schema.Transition(
        name="Cross Dissolve", transition_type=otio.schema.TransitionTypes.SMPTE_Dissolve,
        in_offset=RationalTime(0.5 * FPS, FPS), out_offset=RationalTime(0.5 * FPS, FPS)))
    v1.append(clip("c.mp4", 2.0, 1.2))
    v1.append(clip("b.mp4", 4.0, 1.0))
    timeline.tracks.append(v1)
    otio.adapters.write_to_file(timeline, str(path))
    return path


def test_nle_dissolve_length_and_program_are_kept(ws, lib, tmp_path: Path) -> None:  # noqa: F811
    proj, assets = lib
    original = _plan(proj, [
        PlanClip(id="v1", track=Track.V1, media_asset_id=assets["b.mp4"].id,
                 source_start_seconds=1.0, source_end_seconds=2.7, timeline_start_seconds=0.0),
        PlanClip(id="v2", track=Track.V1, media_asset_id=assets["c.mp4"].id,
                 source_start_seconds=1.5, source_end_seconds=3.2, timeline_start_seconds=0.7,
                 transition_in=PlanTransition(type="crossfade", duration_seconds=1.0)),
        PlanClip(id="v3", track=Track.V1, media_asset_id=assets["b.mp4"].id,
                 source_start_seconds=4.0, source_end_seconds=5.0, timeline_start_seconds=2.4),
    ])
    path = _nle_dissolve_timeline(assets, tmp_path / "edited.otio")
    result = import_edited_timeline(ws, original, path, persist=False)
    v1 = result.plan.track_clips(Track.V1)
    assert v1[1].transition_in.type == "crossfade"
    assert v1[1].transition_in.duration_seconds == pytest.approx(1.0, abs=1 / FPS)
    # The NLE program is 1.2 + 1.2 + 1.0 = 3.4 s and the last cut stays at 2.4 s.
    assert result.plan.program_duration == pytest.approx(3.4, abs=1e-3)
    assert v1[2].timeline_start_seconds == pytest.approx(2.4, abs=1e-3)
    assert not [e for e in result.diff.entries
                if e.kind == DiffKind.TRANSITION], result.diff.summary
    assert not validate_plan(ws, result.plan).errors
