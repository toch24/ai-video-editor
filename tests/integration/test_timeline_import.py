from __future__ import annotations

from pathlib import Path

import opentimelineio as otio
import pytest
from opentimelineio.opentime import RationalTime, TimeRange

from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.domain.common import Provenance, new_id
from ai_video_editor.domain.models import (
    EditDecision,
    ImportStatus,
    MediaAsset,
    MediaRole,
    Project,
    ReferenceTimeline,
    TrackKind,
    TransitionType,
)
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.timeline.importer import (
    import_rendered_reference,
    import_timeline,
    inspect_timeline,
    parse_timecode,
)
from tests.conftest import requires_ffmpeg
from tests.media_factory import make_tone, make_video

pytestmark = requires_ffmpeg
RATE = 25
FIXTURES = Path(__file__).parent.parent / "fixtures"


def rt(seconds: float) -> RationalTime:
    return RationalTime(round(seconds * RATE), RATE)


def otio_clip(path: str, src: float, dur: float, *, avail_start: float = 0.0,
              avail_dur: float = 6.0, name: str | None = None) -> otio.schema.Clip:
    ref = otio.schema.ExternalReference(
        target_url=Path(path).as_uri() if path.startswith("/") else path,
        available_range=TimeRange(rt(avail_start), rt(avail_dur)),
    )
    return otio.schema.Clip(name=name or Path(path).name, media_reference=ref,
                            source_range=TimeRange(rt(avail_start + src), rt(dur)))


@pytest.fixture
def library(ws, media_dir: Path):
    make_video(media_dir / "a.mp4", [("red", 3.0), ("blue", 3.0)], timecode="01:00:00:00")
    make_video(media_dir / "b.mp4", [("green", 6.0)])
    make_video(media_dir / "c.mp4", [("yellow", 6.0)])
    make_tone(media_dir / "song.wav", 10.0)
    proj = Project(id=new_id("proj"), name="ref", media_roots=[str(media_dir.resolve())],
                   content_tags=["travel"])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    return proj, media_dir


def build_timeline(media: Path, *, prefix: str | None = None) -> otio.schema.Timeline:
    def p(name: str) -> str:
        return f"{prefix}/{name}" if prefix else str(media / name)

    tl = otio.schema.Timeline(name="Episode 1")
    tl.global_start_time = rt(3600)
    v1 = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    v1.append(otio_clip(p("a.mp4"), 1.0, 2.0, avail_start=3600))
    v1.append(otio.schema.Transition(
        name="Cross Dissolve", transition_type=otio.schema.TransitionTypes.SMPTE_Dissolve,
        in_offset=rt(0.5), out_offset=rt(0.5)))
    fast = otio_clip(p("b.mp4"), 1.0, 1.6)
    fast.effects.append(otio.schema.LinearTimeWarp(time_scalar=2.0))
    v1.append(fast)
    v1.append(otio_clip(p("c.mp4"), 0.6, 2.0))
    v2 = otio.schema.Track(name="V2", kind=otio.schema.TrackKind.Video)
    v2.append(otio.schema.Gap(source_range=TimeRange(rt(0), rt(1.6))))
    v2.append(otio_clip(p("b.mp4"), 4.0, 1.0))
    a1 = otio.schema.Track(name="A1", kind=otio.schema.TrackKind.Audio)
    a1.append(otio_clip(p("song.wav"), 0.0, 5.6, avail_dur=10.0))
    tl.tracks.extend([v1, v2, a1])
    return tl


def by_track(decisions: list[EditDecision], kind: TrackKind, index: int) -> list[EditDecision]:
    return sorted((d for d in decisions if d.track_kind == kind and d.track_index == index),
                  key=lambda d: d.timeline_start_seconds)


def test_import_otio_maps_media_and_keeps_times_separate(ws, library, tmp_path: Path) -> None:
    proj, media = library
    path = tmp_path / "edit.otio"
    otio.adapters.write_to_file(build_timeline(media), str(path))

    info = inspect_timeline(path)
    assert info["video_tracks"] == 2 and info["audio_tracks"] == 1
    assert info["transitions"] == 1 and info["speed_changes"] == 1

    report = import_timeline(ws, proj, path)
    assert report.unmapped == [] and report.low_confidence == []
    assert report.timeline.import_status == ImportStatus.COMPLETE
    assert report.timeline.duration_seconds == pytest.approx(5.6)
    assets = {a.filename: a.id for a in ws.repo.list(MediaAsset, project_id=proj.id)}

    v1 = by_track(report.decisions, TrackKind.VIDEO, 1)
    assert [d.media_asset_id for d in v1] == [assets["a.mp4"], assets["b.mp4"], assets["c.mp4"]]
    a, b, c = v1
    # Source time is seconds into the file (available range / timecode removed) ...
    assert (a.source_start_seconds, a.source_end_seconds) == pytest.approx((1.0, 3.0))
    # ... and timeline time is 0-based within the sequence.
    assert (a.timeline_start_seconds, a.timeline_end_seconds) == pytest.approx((0.0, 2.0))
    assert b.speed == pytest.approx(2.0)
    assert (b.source_start_seconds, b.source_end_seconds) == pytest.approx((1.0, 4.2))
    assert b.timeline_duration == pytest.approx(1.6)
    assert b.transition_in is not None and b.transition_in.type == TransitionType.CROSSFADE
    assert b.transition_in.duration_seconds == pytest.approx(1.0, abs=0.05)
    assert a.transition_out is not None
    assert (c.timeline_start_seconds, c.source_start_seconds) == pytest.approx((3.6, 0.6))
    assert all(d.mapping_method == "path" and d.mapping_confidence == 1.0 for d in v1)

    (overlay,) = by_track(report.decisions, TrackKind.VIDEO, 2)
    assert overlay.timeline_start_seconds == pytest.approx(1.6)
    assert overlay.source_start_seconds == pytest.approx(4.0)
    (music,) = by_track(report.decisions, TrackKind.AUDIO, 1)
    assert music.media_asset_id == assets["song.wav"]

    stored = ws.repo.get(ReferenceTimeline, report.timeline.id)
    assert Path(stored.raw_import_path).exists() and stored.original_path == str(path)
    assert len(ws.repo.list(EditDecision, reference_timeline_id=stored.id)) == 5

    # Re-importing the same file replaces the previous import.
    import_timeline(ws, proj, path)
    assert len(ws.repo.list(ReferenceTimeline, project_id=proj.id)) == 1
    assert len(ws.repo.list(EditDecision)) == 5


def test_relinks_moved_media_and_reports_missing(ws, library, tmp_path: Path) -> None:
    proj, media = library
    tl = build_timeline(media, prefix="/Volumes/OldDrive/Footage")
    tl.tracks[0].append(otio_clip("/Volumes/OldDrive/Footage/zzz_missing.mov", 0.0, 1.0))
    tl.tracks[0].append(otio_clip(str(media / "c.mp4"), 5.0, 3.0))  # beyond c's 6 s
    path = tmp_path / "moved.otio"
    otio.adapters.write_to_file(tl, str(path))

    report = import_timeline(ws, proj, path)
    assert report.timeline.import_status == ImportStatus.PARTIAL
    assert report.unmapped == ["zzz_missing.mov"]
    assert any("unmapped clips: zzz_missing.mov" in w for w in report.timeline.warnings)
    v1 = by_track(report.decisions, TrackKind.VIDEO, 1)
    assert v1[0].mapping_method == "url_filename" and v1[0].mapping_confidence == 0.9
    missing = next(d for d in v1 if d.source_name == "zzz_missing.mov")
    assert missing.media_asset_id is None  # kept, not dropped
    out_of_range = v1[-1]
    assert out_of_range.mapping_confidence < 0.5
    assert len(report.low_confidence) == 1


def test_fcp7_xml_roundtrip(ws, library, tmp_path: Path) -> None:
    proj, media = library
    path = tmp_path / "premiere_export.xml"
    otio.adapters.write_to_file(build_timeline(media), str(path))
    report = import_timeline(ws, proj, path)
    assert report.unmapped == []
    v1 = by_track(report.decisions, TrackKind.VIDEO, 1)
    assert len(v1) == 3
    assert v1[0].source_start_seconds == pytest.approx(1.0, abs=0.05)
    assert v1[0].timeline_start_seconds == pytest.approx(0.0, abs=0.05)
    assert v1[1].transition_in is not None
    assert len(by_track(report.decisions, TrackKind.VIDEO, 2)) == 1


def test_fcpx_xml_import(ws, library, tmp_path: Path) -> None:
    proj, media = library
    path = tmp_path / "fcp.fcpxml"
    otio.adapters.write_to_file(build_timeline(media), str(path))
    report = import_timeline(ws, proj, path)
    assert report.unmapped == []
    video = [d for d in report.decisions if d.track_kind == TrackKind.VIDEO]
    assert len(video) == 4
    first = min(video, key=lambda d: (d.track_index, d.timeline_start_seconds))
    assert first.source_start_seconds == pytest.approx(1.0, abs=0.05)


def test_edl_uses_names_and_start_timecode(ws, library) -> None:
    proj, _ = library
    report = import_timeline(ws, proj, FIXTURES / "sample.edl", rate=25)
    assets = {a.filename: a.id for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    v1 = by_track(report.decisions, TrackKind.VIDEO, 1)
    assert [d.media_asset_id for d in v1] == [assets["a.mp4"], assets["b.mp4"], assets["c.mp4"]]
    a = v1[0]
    # a.mp4 starts at timecode 01:00:00:00; the EDL source in 01:00:01:00 is 1 s into the file.
    assert a.source_start_seconds == pytest.approx(1.0)
    assert "timecode" in (a.mapping_method or "")
    assert v1[1].source_start_seconds == pytest.approx(2.0)
    assert v1[1].timeline_start_seconds == pytest.approx(2.0)
    assert v1[2].transition_in is not None
    assert v1[2].transition_in.type == TransitionType.CROSSFADE


def test_rate_inferred_for_edl(ws, library) -> None:
    proj, _ = library
    report = import_timeline(ws, proj, FIXTURES / "sample.edl")
    assert any("25" in w for w in report.timeline.warnings)


def test_rendered_reference_is_labelled(ws, media_dir: Path, tmp_path: Path) -> None:
    renders = tmp_path / "renders"
    renders.mkdir()
    make_video(renders / "final.mp4", [("red", 1.5), ("blue", 2.0), ("green", 1.0)])
    proj = Project(id=new_id("proj"), name="r")
    ws.repo.save(proj)
    ingest_path(ws, proj, renders, role=MediaRole.REFERENCE_RENDER)
    asset = ws.repo.list(MediaAsset, project_id=proj.id)[0]
    ws.settings.max_segment_seconds = 1.0  # must not split a finished render
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])
    asset = ws.repo.get(MediaAsset, asset.id)
    report = import_rendered_reference(ws, proj, asset)
    assert report.timeline.provenance == Provenance.RENDERED_OUTPUT
    assert len(report.decisions) == 3
    assert all(d.provenance == Provenance.RENDERED_OUTPUT for d in report.decisions)
    assert report.timeline.warnings


def test_parse_timecode() -> None:
    assert parse_timecode("01:00:00:00", 25) == pytest.approx(3600.0)
    assert parse_timecode("00:00:01:12", 25) == pytest.approx(1.48)
    assert parse_timecode("00:01:00;02", 29.97) == pytest.approx(1800 / 29.97, abs=1e-6)
    assert parse_timecode("garbage", 25) is None
