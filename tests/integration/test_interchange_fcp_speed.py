"""Clip speed in FCP 7 XML (Premiere Pro, DaVinci Resolve).

Premiere writes a constant speed change as a ``Time Remap`` filter on the clipitem
(``effectid`` ``timeremap``, a ``speed`` parameter in percent, ``variablespeed`` 0) and
gives ``in``/``out`` in the *retimed* clip's frames: a 200% clip whose first source frame
is media frame 50 has ``in`` 25, and ``out - in`` equals the clip's length on the
timeline. The exporter writes that structure and the importer reads it back into media
time, so speed survives a round trip through Premiere/Resolve.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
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
from ai_video_editor.errors import PlanValidationError
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.timeline.adapters import read_timeline
from ai_video_editor.timeline.export import export_plan
from ai_video_editor.timeline.importer import import_timeline
from tests.conftest import requires_ffmpeg
from tests.integration.test_export import (
    FRAME,
    assert_segs,
    expected_v1,
    near,
    roundtrip,
)
from tests.media_factory import make_video

pytestmark = requires_ffmpeg
FPS = 25.0


@pytest.fixture
def lib(ws, media_dir: Path):
    make_video(media_dir / "a.mp4", [("red", 4.0), ("blue", 4.0)], timecode="01:00:00:00")
    make_video(media_dir / "b.mp4", [("green", 8.0)])
    make_video(media_dir / "c.mp4", [("yellow", 8.0)])
    make_video(media_dir / "broll.mp4", [("cyan", 6.0)], audio=None)
    proj = Project(id=new_id("proj"), name="speed", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])
    assets = {a.filename: a for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    return proj, assets


def _plan(proj: Project, assets: dict[str, MediaAsset], specs: list[tuple],
          target: float) -> EditPlan:
    """specs: (id, track, file, src_start, src_end, timeline_start, kwargs)."""
    clips = [PlanClip(id=cid, track=track, media_asset_id=assets[name].id,
                      source_start_seconds=a, source_end_seconds=b,
                      timeline_start_seconds=at, **kw)
             for cid, track, name, a, b, at, kw in specs]
    return EditPlan(
        id=new_id("plan"), project_id=proj.id, planner=PlannerInfo(name="hand", version="1"),
        driver=EditDriver.VISUAL, ordering=Ordering.CHRONOLOGICAL,
        target_duration_seconds=target, output=OutputSettings(fps=FPS), clips=clips)


def speed_plan(proj, assets, speed: float) -> EditPlan:
    """1x, then ``speed`` (1 s of programme), then 1x again, hard cuts."""
    src = 1.0 * speed
    return _plan(proj, assets, [
        ("v1a", Track.V1, "b.mp4", 0.0, 1.0, 0.0, {}),
        ("v1b", Track.V1, "c.mp4", 2.0, 2.0 + src, 1.0, {"speed": speed}),
        ("v1c", Track.V1, "b.mp4", 3.0, 4.0, 2.0, {}),
    ], target=3.0)


def mixed_plan(proj, assets) -> EditPlan:
    """Speed changes next to transitions, on a timecode-start file, and on V2."""
    return _plan(proj, assets, [
        ("v1a", Track.V1, "b.mp4", 1.0, 3.0, 0.0, {}),
        # crossfade into a 2x clip: 0.48 s overlap, 4 s of source in 2 s of programme
        ("v1b", Track.V1, "c.mp4", 1.0, 5.0, 1.52,
         {"speed": 2.0, "transition_in": PlanTransition(type="crossfade",
                                                        duration_seconds=0.48)}),
        # 0.5x from the file whose timecode starts at 01:00:00:00, after a dip to black
        ("v1c", Track.V1, "a.mp4", 4.0, 5.0, 3.52,
         {"speed": 0.5, "transition_in": PlanTransition(type="dip_to_black",
                                                        duration_seconds=0.4)}),
        # crossfade out of the 0.5x clip into a 1x clip
        ("v1d", Track.V1, "b.mp4", 5.0, 7.0, 5.12,
         {"transition_in": PlanTransition(type="crossfade", duration_seconds=0.4)}),
        ("v2a", Track.V2, "broll.mp4", 1.0, 2.5, 2.0,
         {"speed": 1.5, "use_source_audio": False}),
    ], target=7.12)


def _clipitems(root: ET.Element, kind: str) -> list[ET.Element]:
    return root.findall(f".//sequence/media/{kind}/track/clipitem")


def _clip_id(item: ET.Element) -> str:
    return (item.findtext("comments/mastercomment1") or "").rsplit("/", 1)[-1]


def _remap(item: ET.Element) -> dict[str, str] | None:
    effect = item.find("filter/effect[effectid='timeremap']")
    if effect is None:
        return None
    params = {p.findtext("parameterid"): p.findtext("value") for p in effect.findall("parameter")}
    return {"name": effect.findtext("name") or "", "category": effect.findtext("effectcategory"),
            "type": effect.findtext("effecttype"), "mediatype": effect.findtext("mediatype"),
            **{k or "": v or "" for k, v in params.items()}}


def test_fcp_xml_writes_a_premiere_time_remap_filter(ws, lib) -> None:
    proj, assets = lib
    plan = speed_plan(proj, assets, 2.0)
    path, warnings = export_plan(ws, plan, "fcp_xml")
    assert not any("speed" in w for w in warnings)
    root = ET.parse(path).getroot()
    video = {_clip_id(i): i for i in _clipitems(root, "video")}
    audio = {_clip_id(i): i for i in _clipitems(root, "audio")}
    remap = _remap(video["v1b"])
    assert remap == {"name": "Time Remap", "category": "motion", "type": "motion",
                     "mediatype": "video", "variablespeed": "0", "speed": "200",
                     "reverse": "FALSE", "frameblending": "FALSE"}
    # the linked sound plays at the same speed
    audio_remap = _remap(audio["v1b"])
    assert audio_remap is not None
    assert (audio_remap["mediatype"], audio_remap["speed"]) == ("audio", "200")
    # 1x clips carry no remap
    assert _remap(video["v1a"]) is None and _remap(audio["v1c"]) is None
    # in/out are retimed frames: source 2.0 s = media frame 50 -> in 25; out - in = 25
    # timeline frames (one second of programme)
    for item in (video["v1b"], audio["v1b"]):
        tin, tout = int(item.findtext("in") or -1), int(item.findtext("out") or -1)
        start, end = int(item.findtext("start") or -1), int(item.findtext("end") or -1)
        assert (tin, tout, start, end) == (25, 50, 25, 50)
    # 1x clips keep plain media frames
    assert int(video["v1c"].findtext("in") or -1) == 75


@pytest.mark.parametrize("speed", [2.0, 0.5])
def test_fcp_xml_round_trip_keeps_constant_speed(ws, lib, speed: float) -> None:
    proj, assets = lib
    plan = speed_plan(proj, assets, speed)
    _, warnings, report, tracks = roundtrip(ws, proj, assets, plan, "fcp_xml")
    assert warnings == []
    assert_segs(tracks[("video", 1)], expected_v1(plan, assets, centred=True), f"{speed}x")
    sped = tracks[("video", 1)][1]
    assert sped.speed == pytest.approx(speed)
    assert near(sped.src, 2.0) and near(sped.src_end, 2.0 + speed)
    # A1 is still the picture's own sound, speed included
    assert [(g.asset, g.src, g.src_end, g.speed) for g in tracks[("audio", 1)]] == [
        (g.asset, g.src, g.src_end, g.speed) for g in tracks[("video", 1)]]
    assert report.timeline.import_status.value == "complete"
    fx = next(d for d in report.decisions if abs(d.speed - speed) < 1e-6).effects
    assert [(e.name, e.supported) for e in fx] == [("Time Remap", True)]


def test_fcp_xml_round_trip_speed_with_transitions(ws, lib) -> None:
    proj, assets = lib
    plan = mixed_plan(proj, assets)
    _, warnings, report, tracks = roundtrip(ws, proj, assets, plan, "fcp_xml")
    assert warnings == []
    got = tracks[("video", 1)]
    assert_segs(got, expected_v1(plan, assets, centred=True), "mixed")
    assert [g.speed for g in got] == pytest.approx([1.0, 2.0, 0.5, 1.0])
    # the 0.5x clip on the 01:00:00:00 file maps back to seconds-into-file
    assert near(got[2].src, 4.0)
    (cut,) = tracks[("video", 2)]
    assert cut.speed == pytest.approx(1.5)
    assert near(cut.at, 2.0) and near(cut.end, 3.0)
    assert near(cut.src, 1.0) and near(cut.src_end, 2.5, 1.5 * FRAME + 1e-3)
    assert not report.unmapped and not report.low_confidence


def test_speed_warning_is_kept_only_for_fcpx(ws, lib) -> None:
    proj, assets = lib
    plan = speed_plan(proj, assets, 2.0)
    assert not any("speed" in w for w in export_plan(ws, plan, "fcp_xml")[1])
    assert any("clip speed" in w for w in export_plan(ws, plan, "fcpx_xml")[1])


def test_reimported_fcp_xml_records_no_speed_change(ws, lib) -> None:
    """An untouched fcp_xml export is not mistaken for the user changing speeds."""
    from ai_video_editor.feedback.diff import DiffKind, import_edited_timeline

    proj, assets = lib
    plan = mixed_plan(proj, assets)
    ws.repo.save(plan)
    path, _ = export_plan(ws, plan, "fcp_xml")
    result = import_edited_timeline(ws, plan, path, persist=False)
    kinds = {e.kind for e in result.diff.entries}
    assert DiffKind.SPEED not in kinds and DiffKind.TRIM not in kinds, [
        e.detail for e in result.diff.entries if e.kind != DiffKind.KEEP]
    assert [c.speed for c in result.plan.track_clips(Track.V1)] == pytest.approx(
        [1.0, 2.0, 0.5, 1.0])


# ---------------------------------------------------------------- Premiere-style file

def _file(fid: str, name: str, frames: int, tc: str, tc_frame: int) -> str:
    return f"""
            <file id="{fid}">
              <name>{name}</name>
              <pathurl>file://localhost/Volumes/Shoot/{name}</pathurl>
              <rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>
              <duration>{frames}</duration>
              <timecode>
                <rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>
                <string>{tc}</string>
                <frame>{tc_frame}</frame>
                <displayformat>NDF</displayformat>
              </timecode>
              <media>
                <video><samplecharacteristics><width>320</width><height>180</height>
                </samplecharacteristics></video>
                <audio><channelcount>1</channelcount></audio>
              </media>
            </file>"""


def _remap_filter(speed: str, *, variable: str = "0", reverse: str = "FALSE",
                  mediatype: str = "video") -> str:
    graph = """
              <parameter authoringApp="PremierePro">
                <parameterid>graphdict</parameterid>
                <name>graphdict</name>
                <valuemin>0</valuemin>
                <valuemax>100</valuemax>
                <value>0</value>
                <keyframe><when>0</when><value>0</value></keyframe>
                <keyframe><when>50</when><value>100</value></keyframe>
                <interpolation><name>FCPCurve</name></interpolation>
              </parameter>""" if variable == "1" else ""
    return f"""
            <filter>
              <effect>
                <name>Time Remap</name>
                <effectid>timeremap</effectid>
                <effectcategory>motion</effectcategory>
                <effecttype>motion</effecttype>
                <mediatype>{mediatype}</mediatype>
                <parameter authoringApp="PremierePro">
                  <parameterid>variablespeed</parameterid>
                  <name>variablespeed</name>
                  <valuemin>0</valuemin>
                  <valuemax>1</valuemax>
                  <value>{variable}</value>
                </parameter>
                <parameter authoringApp="PremierePro">
                  <parameterid>speed</parameterid>
                  <name>speed</name>
                  <valuemin>-100000</valuemin>
                  <valuemax>100000</valuemax>
                  <value>{speed}</value>
                </parameter>
                <parameter authoringApp="PremierePro">
                  <parameterid>reverse</parameterid>
                  <name>reverse</name>
                  <value>{reverse}</value>
                </parameter>
                <parameter authoringApp="PremierePro">
                  <parameterid>frameblending</parameterid>
                  <name>frameblending</name>
                  <value>FALSE</value>
                </parameter>{graph}
              </effect>
            </filter>"""


def _clipitem(cid: str, name: str, file_xml: str, start: int, end: int, tin: int, tout: int,
              duration: int, extra: str = "") -> str:
    ticks = 254016000000 // 25
    return f"""
          <clipitem id="{cid}">
            <masterclipid>master-{name}</masterclipid>
            <name>{name}</name>
            <enabled>TRUE</enabled>
            <duration>{duration}</duration>
            <rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>
            <start>{start}</start>
            <end>{end}</end>
            <in>{tin}</in>
            <out>{tout}</out>
            <pproTicksIn>{tin * ticks}</pproTicksIn>
            <pproTicksOut>{tout * ticks}</pproTicksOut>
            <alphatype>none</alphatype>
            <pixelaspectratio>square</pixelaspectratio>
            <anamorphic>FALSE</anamorphic>{file_xml}{extra}
          </clipitem>"""


def premiere_xml() -> str:
    """A Premiere Pro 'Export > Final Cut Pro XML' of a 25 fps sequence, hand-written.

    V1: b.mp4 1x [0, 25) | c.mp4 200% [25, 75) | dissolve centred on 75 | a.mp4 50%
    [75, 125) on a file whose timecode starts at 01:00:00:00 | b.mp4 ramp [125, 150)
    | c.mp4 reversed [150, 175). A1: the 200% clip's sound, with its own Time Remap.
    """
    b = _file("file-1", "b.mp4", 200, "00:00:00:00", 0)
    c = _file("file-2", "c.mp4", 200, "00:00:00:00", 0)
    a = _file("file-3", "a.mp4", 200, "01:00:00:00", 90000)
    v1 = "".join([
        _clipitem("clipitem-1", "b.mp4", b, 0, 25, 25, 50, 200),
        # 200%: media frames 50..150 play in 50 timeline frames; in/out are retimed (25..75)
        # and run 5 frames past the cut into the dissolve's handle.
        _clipitem("clipitem-2", "c.mp4", c, 25, -1, 25, 80, 100, _remap_filter("200")),
        """
          <transitionitem>
            <start>70</start>
            <end>80</end>
            <alignment>center</alignment>
            <cutPointTicks>50803200000</cutPointTicks>
            <rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>
            <effect>
              <name>Cross Dissolve</name>
              <effectid>Cross Dissolve</effectid>
              <effectcategory>Dissolve</effectcategory>
              <effecttype>transition</effecttype>
              <mediatype>video</mediatype>
              <wipecode>0</wipecode>
              <wipeaccuracy>100</wipeaccuracy>
              <startratio>0</startratio>
              <endratio>1</endratio>
              <reverse>FALSE</reverse>
            </effect>
          </transitionitem>""",
        # 50%: retimed in 195 = media frame 97.5 -> 3.9 s into a.mp4 (handle starts 5 earlier)
        _clipitem("clipitem-3", "a.mp4", a, -1, 125, 195, 250, 400, _remap_filter("50")),
        _clipitem("clipitem-4", "b.mp4", '\n            <file id="file-1"/>', 125, 150, 60,
                  85, 120, _remap_filter("166.6667", variable="1")),
        _clipitem("clipitem-5", "c.mp4", '\n            <file id="file-2"/>', 150, 175, 10, 35,
                  200, _remap_filter("100", reverse="TRUE")),
    ])
    a1 = _clipitem("clipitem-6", "c.mp4", '\n            <file id="file-2"/>', 25, 75, 25, 75,
                   100, _remap_filter("200", mediatype="audio")
                   + "\n            <sourcetrack><mediatype>audio</mediatype>"
                     "<trackindex>1</trackindex></sourcetrack>")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="4">
  <sequence id="sequence-1">
    <uuid>6f3c2a52-0000-4000-8000-000000000001</uuid>
    <duration>175</duration>
    <rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>
    <name>Speed Test</name>
    <media>
      <video>
        <format><samplecharacteristics><rate><timebase>25</timebase></rate>
          <width>320</width><height>180</height></samplecharacteristics></format>
        <track>{v1}
          <enabled>TRUE</enabled>
          <locked>FALSE</locked>
        </track>
      </video>
      <audio>
        <numOutputChannels>2</numOutputChannels>
        <track>{a1}
          <enabled>TRUE</enabled>
          <locked>FALSE</locked>
        </track>
      </audio>
    </media>
    <timecode>
      <rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>
      <string>00:00:00:00</string>
      <frame>0</frame>
      <displayformat>NDF</displayformat>
    </timecode>
  </sequence>
</xmeml>
"""


def test_premiere_time_remap_is_read_into_media_time(tmp_path: Path) -> None:
    path = tmp_path / "premiere_speed.xml"
    path.write_text(premiere_xml(), encoding="utf-8")
    raw = read_timeline(path)
    v1 = sorted((c for c in raw.clips if c.track_kind == TrackKind.VIDEO),
                key=lambda c: c.timeline_start)
    assert [c.name for c in v1] == ["b.mp4", "c.mp4", "a.mp4", "b.mp4", "c.mp4"]
    plain, fast, slow, ramp, rev = v1
    assert (plain.speed, plain.source_start) == (1.0, pytest.approx(1.0))
    # 200%: retimed in 25 -> media frame 50 = 2.0 s; the clip runs to the dissolve's cut
    assert fast.speed == pytest.approx(2.0)
    assert fast.source_start == pytest.approx(2.0)
    assert (fast.timeline_start, fast.timeline_end) == (pytest.approx(1.0), pytest.approx(3.0))
    assert fast.source_duration == pytest.approx(4.0)
    assert fast.transition_out is not None and fast.transition_out.type.value == "crossfade"
    # 50% after the centred dissolve: 5 retimed frames into the handle -> in 200 -> media
    # frame 100 after the 01:00:00:00 start, kept as media time with available_start
    assert slow.speed == pytest.approx(0.5)
    assert slow.available_start == pytest.approx(3600.0)
    assert slow.source_start - slow.available_start == pytest.approx(4.0)
    assert (slow.timeline_start, slow.timeline_end) == (pytest.approx(3.0), pytest.approx(5.0))
    assert slow.source_duration == pytest.approx(1.0)
    # a speed ramp is imported at its average speed and reported as not applied
    assert ramp.speed == pytest.approx(1.666667)
    assert ramp.source_start == pytest.approx(60 * 1.666667 / 25)
    assert [(e.name, e.supported) for e in ramp.effects] == [("Time Remap", False)]
    # reverse playback cannot be represented: kept at 1x on its in point, reported
    assert rev.speed == 1.0 and rev.source_start == pytest.approx(0.4)
    assert [(e.name, e.supported) for e in rev.effects] == [("Time Remap", False)]
    assert any("speed ramp" in w for w in raw.warnings)
    assert any("reverse" in w for w in raw.warnings)
    # constant remaps are supported effects
    assert [(e.name, e.supported) for e in fast.effects] == [("Time Remap", True)]
    (sound,) = [c for c in raw.clips if c.track_kind == TrackKind.AUDIO]
    assert sound.speed == pytest.approx(2.0) and sound.source_start == pytest.approx(2.0)


def test_premiere_speed_export_imports_against_the_catalog(ws, lib, tmp_path: Path) -> None:
    proj, assets = lib
    path = tmp_path / "premiere_speed.xml"
    path.write_text(premiere_xml(), encoding="utf-8")
    report = import_timeline(ws, proj, path)
    v1 = sorted((d for d in report.decisions
                 if d.track_kind == TrackKind.VIDEO and d.track_index == 1),
                key=lambda d: d.timeline_start_seconds)
    names = {a.id: n for n, a in assets.items()}
    assert [names[d.media_asset_id or ""] for d in v1] == [
        "b.mp4", "c.mp4", "a.mp4", "b.mp4", "c.mp4"]
    fast, slow = v1[1], v1[2]
    assert fast.speed == pytest.approx(2.0)
    assert (fast.source_start_seconds, fast.source_end_seconds) == (2.0, 6.0)
    # the 01:00:00:00 file: media time made relative to the file, not the timecode
    assert slow.speed == pytest.approx(0.5)
    assert (slow.source_start_seconds, slow.source_end_seconds) == (4.0, 5.0)
    assert all(d.mapping_confidence >= 0.5 for d in v1)
    # the ramp and the reversed clip are kept but flag the import as partial
    assert report.timeline.import_status.value == "partial"


def test_export_refuses_a_plan_with_unknown_assets(ws, lib) -> None:
    proj, assets = lib
    plan = speed_plan(proj, assets, 2.0)
    plan.clips[1].media_asset_id = "asset_doesnotexist"
    for fmt in ("otio", "fcp_xml", "fcpx_xml", "edl"):
        with pytest.raises(PlanValidationError, match="asset_doesnotexist does not exist"):
            export_plan(ws, plan, fmt)
    # refused before anything is written
    exports = ws.settings.outputs_dir / "exports"
    assert not exports.exists() or not list(exports.iterdir())


def test_export_refuses_an_invalid_plan(ws, lib) -> None:
    proj, assets = lib
    plan = speed_plan(proj, assets, 2.0)
    plan.clips[1].speed = 9.0  # outside the supported range
    with pytest.raises(PlanValidationError, match=r"speed 9\.0 outside") as info:
        export_plan(ws, plan, "fcp_xml")
    assert any("speed 9.0" in e for e in info.value.errors)


@pytest.mark.parametrize("value", ["0", "nan", "inf", "", "fast"])
def test_unusable_time_remap_speeds_import_at_1x_with_a_warning(tmp_path: Path,
                                                                 value: str) -> None:
    """A hold (0%) or a non-number from the file never becomes a NaN/zero speed."""
    xml = premiere_xml().replace("<value>200</value>", f"<value>{value}</value>", 1)
    path = tmp_path / "odd.xml"
    path.write_text(xml, encoding="utf-8")
    raw = read_timeline(path)
    odd = next(c for c in raw.clips if c.track_kind == TrackKind.VIDEO and c.name == "c.mp4"
               and abs(c.timeline_start - 1.0) < 1e-6)
    assert odd.speed == 1.0 and odd.source_start == pytest.approx(1.0)  # in 25 at 1x
    (info,) = odd.effects
    assert info.supported is False and info.parameters["speed"] == 1.0
    assert any("Time Remap" in w and "1x" in w for w in raw.warnings)
