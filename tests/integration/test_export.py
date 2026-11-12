from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import pytest

from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import MediaAsset, Project, TrackKind
from ai_video_editor.domain.plan import (
    EditPlan,
    OutputSettings,
    PlanClip,
    PlannerInfo,
    PlanTransition,
    Track,
)
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.errors import EditorError, PathNotAllowedError
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.timeline.export import export_plan
from ai_video_editor.timeline.importer import import_timeline
from tests.conftest import requires_ffmpeg
from tests.media_factory import make_click_track, make_video

pytestmark = requires_ffmpeg
FPS = 25.0


@pytest.fixture
def lib(ws, media_dir: Path):
    make_video(media_dir / "a.mp4", [("red", 3.0), ("blue", 3.0)], timecode="01:00:00:00")
    make_video(media_dir / "b.mp4", [("green", 6.0)])
    make_video(media_dir / "c.mp4", [("yellow", 6.0)])
    make_video(media_dir / "broll.mp4", [("cyan", 5.0)], audio=None)
    make_click_track(media_dir / "music.wav", bpm=120, seconds=20)
    proj = Project(id=new_id("proj"), name="exp", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])
    assets = {a.filename: a for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    return proj, assets



def hand_plan(proj: Project, assets: dict[str, MediaAsset]) -> EditPlan:
    def clip(cid, track, name, a, b, at, **kw):
        return PlanClip(id=cid, track=track, media_asset_id=assets[name].id,
                        source_start_seconds=a, source_end_seconds=b,
                        timeline_start_seconds=at, **kw)

    return EditPlan(
        id=new_id("plan"), project_id=proj.id, planner=PlannerInfo(name="hand", version="1"),
        driver=EditDriver.MUSIC, ordering=Ordering.CHRONOLOGICAL, target_duration_seconds=7.5,
        output=OutputSettings(fps=FPS),
        clips=[
            clip("v1a", Track.V1, "a.mp4", 1.0, 3.0, 0.0),
            # crossfade: overlaps v1a by 0.48s, so starts at 1.52
            clip("v1b", Track.V1, "b.mp4", 0.0, 2.0, 1.52,
                 transition_in=PlanTransition(type="crossfade", duration_seconds=0.48)),
            # 2x speed: 2s of source in 1s on the timeline
            clip("v1c", Track.V1, "c.mp4", 1.0, 3.0, 3.52, speed=2.0),
            # dip to black does not overlap the previous clip
            clip("v1d", Track.V1, "a.mp4", 4.0, 6.0, 4.52,
                 transition_in=PlanTransition(type="dip_to_black", duration_seconds=0.4)),
            clip("v2a", Track.V2, "broll.mp4", 1.0, 2.0, 2.52, use_source_audio=False),
            clip("m1a", Track.M1, "music.wav", 2.0, 8.48, 0.0, use_source_audio=False),
        ],
    )



FRAME = 1.0 / FPS
FORMATS = ["otio", "fcp_xml", "fcpx_xml", "edl"]
CENTRED = ["otio", "fcp_xml", "fcpx_xml"]  # transition centred on the cut


@dataclass
class Seg:
    """One imported clip, reduced to what the plan can be compared with."""

    asset: str
    src: float
    src_end: float
    at: float
    end: float
    speed: float
    trans: tuple[str, float] | None


def roundtrip(ws, proj, assets, plan, fmt):
    """Export, re-import and group the decisions by (kind, track index)."""
    path, warnings = export_plan(ws, plan, fmt)
    report = import_timeline(ws, proj, path, rate=plan.output.fps)
    names = {a.id: n for n, a in assets.items()}
    tracks: dict[tuple[str, int], list[Seg]] = {}
    for d in report.decisions:
        assert d.media_asset_id, f"unmapped clip {d.source_name} in {fmt}"
        tr = d.transition_in
        tracks.setdefault((d.track_kind.value, d.track_index), []).append(Seg(
            names[d.media_asset_id], d.source_start_seconds, d.source_end_seconds,
            d.timeline_start_seconds, d.timeline_end_seconds, d.speed,
            (tr.type.value, tr.duration_seconds) if tr else None))
    for segs in tracks.values():
        segs.sort(key=lambda g: g.at)
    return path, warnings, report, tracks


def near(a: float, b: float, tol: float = FRAME + 1e-3) -> bool:
    # One frame, plus float noise: the FCPX reader floors e.g. 58/25s to frame 57.
    return abs(a - b) <= tol


def expected_v1(plan, assets, *, centred: bool, keep_speed: bool = True,
                keep_trans: bool = True) -> list[Seg]:
    """The V1 the importer should report, from the documented geometry (not the exporter).

    centred: a crossfade (plan overlap [S, S+d)) becomes a cut at S+d/2 with the incoming
    clip's source advanced to match. Otherwise (EDL) the dissolve starts at S and the
    outgoing clip ends there, so geometry equals the plan's own.
    """
    names = {a.id: n for n, a in assets.items()}
    prim = plan.track_clips(Track.V1)
    out: list[Seg] = []
    for i, c in enumerate(prim):
        t = c.transition_in if i else None
        cross = t is not None and t.type == "crossfade"
        cut = t.type != "cut" if t else False
        start = c.timeline_start_seconds
        src = c.source_start_seconds
        if cross and centred:
            shift = t.duration_seconds / 2
            start += shift
            src += shift * c.speed
        end = c.timeline_end_seconds
        if i + 1 < len(prim):
            nxt = prim[i + 1]
            if nxt.transition_in.type == "crossfade":
                end = nxt.timeline_start_seconds + (
                    nxt.transition_in.duration_seconds / 2 if centred else 0.0)
        speed = c.speed if keep_speed else 1.0
        src_end = src + (end - start) * (c.speed if keep_speed else 1.0)
        if cut and keep_trans:
            label = ("crossfade" if (cross or not centred) else "dip_to_black",
                     t.duration_seconds)
        else:
            label = None
        out.append(Seg(names[c.media_asset_id], src, src_end, start, end, speed, label))
    return out


def assert_segs(got: list[Seg], want: list[Seg], what: str) -> None:
    assert [g.asset for g in got] == [w.asset for w in want], what
    for g, w in zip(got, want, strict=True):
        label = f"{what}: {w.asset}@{w.at}"
        assert near(g.at, w.at), label
        assert near(g.end, w.end), label
        assert near(g.src, w.src), label
        assert near(g.src_end, w.src_end), label
        assert g.speed == pytest.approx(w.speed, abs=1e-3), label
        if w.trans is None:
            assert g.trans is None, label
        else:
            assert g.trans is not None, label
            assert g.trans[0] == w.trans[0], label
            assert near(g.trans[1], w.trans[1]), label


@pytest.mark.parametrize("fmt", FORMATS)
def test_hand_plan_v1_round_trip(ws, lib, fmt) -> None:
    proj, assets = lib
    plan = hand_plan(proj, assets)
    _, _, _, tracks = roundtrip(ws, proj, assets, plan, fmt)
    want = expected_v1(plan, assets, centred=fmt in CENTRED,
                       keep_speed=fmt != "fcpx_xml",
                       keep_trans=fmt != "fcpx_xml")
    got = tracks[("video", 1)]
    assert_segs(got, want, fmt)
    # V1 stays gapless: every clip starts where the previous one ended
    for prev, nxt in itertools.pairwise(got):
        assert near(prev.end, nxt.at, 1e-3)
    # the clip from the timecode-start file maps back to the same seconds-into-file
    tc_clips = [g for g in got if g.asset == "a.mp4"]
    assert near(tc_clips[0].src, 1.0) and near(tc_clips[1].src, 4.0)
    assert near(tc_clips[1].src_end, 6.0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_hand_plan_transition_kinds(ws, lib, fmt) -> None:
    """OTIO and FCP 7 keep dissolve vs dip; FCPX drops both; EDL has only dissolves."""
    proj, assets = lib
    _, _, _, tracks = roundtrip(ws, proj, assets, hand_plan(proj, assets), fmt)
    kinds = [g.trans for g in tracks[("video", 1)]]
    if fmt in ("otio", "fcp_xml"):
        assert kinds[1] == ("crossfade", pytest.approx(0.48, abs=FRAME))
        assert kinds[3] == ("dip_to_black", pytest.approx(0.40, abs=FRAME))
        assert kinds[0] is None and kinds[2] is None
    elif fmt == "edl":
        assert [k[0] if k else None for k in kinds] == [None, "crossfade", None, "crossfade"]
    else:
        assert kinds == [None] * 4


@pytest.mark.parametrize("fmt", ["otio", "fcp_xml", "fcpx_xml"])
def test_hand_plan_other_tracks(ws, lib, fmt) -> None:
    proj, assets = lib
    plan = hand_plan(proj, assets)
    _, warnings, report, tracks = roundtrip(ws, proj, assets, plan, fmt)
    # V2 cutaway keeps its place and source range
    (cut,) = tracks[("video", 2)]
    assert (cut.asset, cut.speed) == ("broll.mp4", 1.0)
    assert near(cut.at, 2.52) and near(cut.end, 3.52)
    assert near(cut.src, 1.0) and near(cut.src_end, 2.0)
    # A1 is the V1 picture's own sound, clip for clip
    v1, a1 = tracks[("video", 1)], tracks[("audio", 1)]
    assert [(g.asset, g.at, g.end, g.src, g.src_end) for g in a1] == [
        (g.asset, g.at, g.end, g.src, g.src_end) for g in v1]
    # A2 is the music bed, mapped to the music asset, not to any footage
    (bed,) = tracks[("audio", 2)]
    assert bed.asset == "music.wav"
    assert near(bed.at, 0.0) and near(bed.end, 6.48)
    assert near(bed.src, 2.0) and near(bed.src_end, 8.48)
    assert report.timeline.video_track_count == 2 and report.timeline.audio_track_count == 2
    assert near(report.timeline.duration_seconds or 0.0, 6.52)
    assert not report.unmapped
    # only FCPX loses the 2x clip's speed
    assert any("clip speed" in w for w in warnings) == (fmt == "fcpx_xml")
    if fmt != "fcpx_xml":
        assert warnings == []


def test_speed_is_preserved_only_where_the_format_carries_it(ws, lib) -> None:
    proj, assets = lib
    plan = hand_plan(proj, assets)
    speeds = {}
    for fmt in FORMATS:
        _, warnings, _, tracks = roundtrip(ws, proj, assets, plan, fmt)
        fast = next(g for g in tracks[("video", 1)] if g.asset == "c.mp4")
        speeds[fmt] = fast.speed
        # the 2x clip still occupies one second of programme either way
        assert near(fast.end - fast.at, 1.0)
        assert bool(any("clip speed" in w for w in warnings)) == (fmt == "fcpx_xml")
    assert speeds == {"otio": 2.0, "fcp_xml": 2.0, "fcpx_xml": 1.0, "edl": 2.0}


def test_fcpx_reports_dropped_transitions(ws, lib) -> None:
    proj, assets = lib
    _, warnings = export_plan(ws, hand_plan(proj, assets), "fcpx_xml")
    assert any("drops transitions" in w and "2" in w for w in warnings)


def test_edl_is_v1_only_and_names_dropped_tracks(ws, lib) -> None:
    proj, assets = lib
    plan = hand_plan(proj, assets)
    _, warnings, _, tracks = roundtrip(ws, proj, assets, plan, "edl")
    assert set(tracks) == {("video", 1)}
    assert warnings[0] == "EDL holds one video track; dropped V2, A1, A2"
    assert any("dip to black" in w for w in warnings)
    # without cutaways, source sound or music nothing is reported as dropped
    plan.clips = [c for c in plan.clips if c.track == Track.V1]
    for c in plan.clips:
        c.use_source_audio = False
    _, warnings = export_plan(ws, plan, "edl")
    assert not any("dropped" in w for w in warnings)


def test_edl_events_are_self_consistent(ws, lib) -> None:
    """Source span = record span x speed, and a dissolve event names its own media."""
    proj, assets = lib
    path, _ = export_plan(ws, hand_plan(proj, assets), "edl")
    text = path.read_text()
    events = [ln for ln in text.splitlines() if ln[:3].isdigit() and len(ln.split()) >= 8]

    def frames(tc: str) -> int:
        h, m, sec, f = (int(x) for x in tc.split(":"))
        return ((h * 60 + m) * 60 + sec) * 25 + f

    spans = []
    for ln in events:
        parts = ln.split()
        s_in, s_out, r_in, r_out = (frames(t) for t in parts[-4:])
        spans.append((parts[3], s_out - s_in, r_out - r_in))
    # the 2x clip: 50 source frames in 25 record frames
    assert ("C", 50, 25) in spans
    dissolves = [ln for ln in events if ln.split()[3] == "D"]
    assert len(dissolves) == 2
    blocks = text.split("\n002  ")  # the b.mp4 dissolve carries b.mp4's path, not a.mp4's
    assert "b.mp4" in blocks[-1].split("\n003")[0]
    assert text.count("M2 ") == 1


def test_crossfade_midpoint_geometry_in_otio(ws, lib) -> None:
    """The documented export geometry, checked on the OTIO itself."""
    import opentimelineio as otio

    proj, assets = lib
    plan = hand_plan(proj, assets)
    path, _ = export_plan(ws, plan, "otio")
    tl = otio.adapters.read_from_file(str(path))
    v1 = next(t for t in tl.tracks if t.name == "V1")
    items = list(v1)
    kinds = [type(i).__name__ for i in items]
    assert kinds == ["Clip", "Transition", "Clip", "Clip", "Transition", "Clip"]
    xfade = items[1]
    assert (xfade.in_offset.value, xfade.out_offset.value) == (6, 6)  # 0.48s at 25 fps
    dip = items[4]
    assert (dip.in_offset.value, dip.out_offset.value) == (5, 5)
    # cut at the middle of the plan overlap [1.52, 2.00): 1.76s = frame 44
    assert v1.range_of_child(items[2]).start_time.value == 44
    # nothing is lost between the plan and the clips: gapless to the plan's end
    assert v1.duration().value == 163
    meta = items[0].metadata["ai_video_editor"]
    assert meta["clip_id"] == "v1a" and meta["plan_id"] == plan.id
    # the A1 twin of a V1 clip carries its own track tag so writers cannot merge them
    a1 = next(t for t in tl.tracks if t.name == "A1")
    assert a1[0].metadata["ai_video_editor"]["track"] == "A1"
    assert items[0].metadata["ai_video_editor"]["track"] == "V1"


def test_fcp_xml_audio_clips_are_not_dangling_references(ws, lib) -> None:
    """Regression: identical V1/A1 clips used to be written as empty <clipitem id=.../>."""
    import xml.etree.ElementTree as ET

    proj, assets = lib
    path, _ = export_plan(ws, hand_plan(proj, assets), "fcp_xml")
    root = ET.parse(path).getroot()
    audio_items = root.findall(".//audio/track/clipitem")
    assert len(audio_items) == 5  # four A1 clips + the music bed
    assert all(item.find("file") is not None and item.find("in") is not None
               for item in audio_items)


def test_non_integer_frames_and_different_output_fps(ws, lib) -> None:
    """A 30 fps programme from 25 fps media: positions stay within one 30 fps frame."""
    proj, assets = lib
    plan = hand_plan(proj, assets)
    plan.output = OutputSettings(fps=30.0)
    # nudge everything after the first V1 clip off the 30 fps grid; that clip grows by the
    # same 0.01 s so V1 still starts at 0 without a gap (export validates the plan)
    for c in plan.clips:
        if c.id == "v1a":
            c.source_end_seconds += 0.01
        else:
            c.timeline_start_seconds += 0.01
    for fmt in ("otio", "fcp_xml"):
        report = import_timeline(ws, proj, export_plan(ws, plan, fmt)[0], rate=30.0)
        names = {a.id: n for n, a in assets.items()}
        v1 = sorted((d for d in report.decisions
                     if d.track_kind == TrackKind.VIDEO and d.track_index == 1),
                    key=lambda d: d.timeline_start_seconds)
        assert [names[d.media_asset_id or ""] for d in v1] == [
            "a.mp4", "b.mp4", "c.mp4", "a.mp4"]
        for prev, nxt in itertools.pairwise(v1):
            assert abs(prev.timeline_end_seconds - nxt.timeline_start_seconds) < 1e-3
        assert abs(v1[0].timeline_start_seconds - 0.0) <= 1 / 30 + 1e-6
        assert abs(v1[-1].timeline_end_seconds - plan.program_duration) <= 2 / 30
        assert abs(v1[0].source_start_seconds - 1.0) <= 1 / 30 + 1e-6


def test_export_paths_and_errors(ws, lib, tmp_path: Path) -> None:
    proj, assets = lib
    plan = hand_plan(proj, assets)
    path, _ = export_plan(ws, plan, "otio")
    assert path.parent == ws.settings.outputs_dir / "exports" and path.suffix == ".otio"
    custom, _ = export_plan(ws, plan, "otio", ws.settings.outputs_dir / "x" / "mine.otio")
    assert custom.exists()
    with pytest.raises(PathNotAllowedError):
        export_plan(ws, plan, "otio", tmp_path / "elsewhere" / "p.otio")
    with pytest.raises(EditorError, match="unknown export format"):
        export_plan(ws, plan, "aaf")
    empty = plan.model_copy(update={"clips": []})
    with pytest.raises(EditorError, match="no V1 clips"):
        export_plan(ws, empty, "otio")


@pytest.mark.parametrize("fmt", FORMATS)
def test_planner_output_round_trips(ws, lib, fmt) -> None:
    proj, assets = lib
    plan = make_plan(ws, PlanRequest(
        project_id=proj.id, target_duration_seconds=8.0, use_profile=False, fps=FPS,
        music_asset_ids=[assets["music.wav"].id])).plan
    _, _, _, tracks = roundtrip(ws, proj, assets, plan, fmt)
    want = expected_v1(plan, assets, centred=fmt in CENTRED,
                       keep_speed=fmt != "fcpx_xml", keep_trans=fmt != "fcpx_xml")
    got = tracks[("video", 1)]
    assert_segs(got, want, f"planner/{fmt}")
    assert near(got[-1].end, plan.program_duration, 2 * FRAME)
    if fmt != "edl" and plan.track_clips(Track.M1):
        # empty A1 (music-driven plans drop source sound) may not be written, so look the
        # bed up by asset rather than by track number
        beds = [g for (kind, _), segs in tracks.items() if kind == "audio"
                for g in segs if g.asset == "music.wav"]
        assert beds and near(beds[0].at, plan.track_clips(Track.M1)[0].timeline_start_seconds)


def test_cli_export_and_formats(ws, lib) -> None:
    from click.testing import CliRunner

    from ai_video_editor.cli import cli
    from ai_video_editor.cli_export import register

    register(cli)
    proj, assets = lib
    plan = hand_plan(proj, assets)
    ws.repo.save(plan)
    base = ["--data-dir", str(ws.settings.data_dir), "--outputs-dir", str(ws.settings.outputs_dir)]
    runner = CliRunner()

    res = runner.invoke(cli, [*base, "export", plan.id])
    assert res.exit_code == 0, res.output
    assert f"{plan.id}.otio" in res.output and "warning" not in res.output

    res = runner.invoke(cli, [*base, "export", plan.id, "--format", "edl"])
    assert res.exit_code == 0, res.output
    assert f"{plan.id}.edl" in res.output
    assert "warning: EDL holds one video track; dropped V2, A1, A2" in res.output

    res = runner.invoke(cli, [*base, "export", plan.id, "--format", "fcpx_xml", "--output",
                              str(ws.settings.outputs_dir / "mine.fcpxml")])
    assert res.exit_code == 0, res.output
    assert (ws.settings.outputs_dir / "mine.fcpxml").exists()

    res = runner.invoke(cli, [*base, "export", plan.id, "--format", "aaf"])
    assert res.exit_code != 0

    res = runner.invoke(cli, [*base, "export", "formats"])
    assert res.exit_code == 0
    for name in FORMATS:
        assert name in res.output
    assert "Final Cut Pro" in res.output and "Premiere" in res.output
