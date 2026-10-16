"""NTSC (1000/1001) rates through EDL and FCPXML: export, re-import and NLE re-import.

The app carries 29.97-style rates rounded to three decimals (``PlanningContext``), so the
interchange layer must snap them to the exact SMPTE rate before talking to OTIO.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from ai_video_editor.domain.plan import OutputSettings, Track
from ai_video_editor.feedback.diff import DiffKind, import_edited_timeline
from ai_video_editor.timeline.adapters import read_timeline
from ai_video_editor.timeline.export import export_plan
from tests.conftest import requires_ffmpeg
from tests.integration.test_export import (  # noqa: F401 - fixture
    CENTRED,
    assert_segs,
    expected_v1,
    hand_plan,
    lib,
    near,
    roundtrip,
)

pytestmark = requires_ffmpeg
NTSC = [23.976, 29.97, 59.94]


@pytest.mark.parametrize("fmt", ["otio", "fcp_xml", "fcpx_xml", "edl"])
@pytest.mark.parametrize("fps", NTSC)
def test_ntsc_v1_round_trip(ws, lib, fmt, fps) -> None:  # noqa: F811
    proj, assets = lib
    plan = hand_plan(proj, assets)
    plan.output = OutputSettings(fps=fps)
    _, _, report, tracks = roundtrip(ws, proj, assets, plan, fmt)
    want = expected_v1(plan, assets, centred=fmt in CENTRED, keep_speed=fmt in ("otio", "edl"),
                       keep_trans=fmt != "fcpx_xml")
    got = tracks[("video", 1)]
    assert_segs(got, want, f"{fmt}@{fps}")
    for prev, nxt in itertools.pairwise(got):
        assert near(prev.end, nxt.at, 1e-3)
    # The reader reports the exact rate, not OTIO's integer-truncated one.
    assert report.timeline.frame_rate == pytest.approx(fps, abs=1e-3)


def test_fcpx_ntsc_writes_rational_frame_duration(ws, lib) -> None:  # noqa: F811
    proj, assets = lib
    plan = hand_plan(proj, assets)
    for fps, duration in ((23.976, "1001/24000s"), (29.97, "1001/30000s"),
                          (59.94, "1001/60000s")):
        plan.output = OutputSettings(fps=fps)
        path, _ = export_plan(ws, plan, "fcpx_xml")
        text = path.read_text()
        assert f'frameDuration="{duration}"' in text


def test_fcpx_unsupported_rate_is_a_clear_error(ws, lib) -> None:  # noqa: F811
    from ai_video_editor.errors import EditorError

    proj, assets = lib
    plan = hand_plan(proj, assets)
    plan.output = OutputSettings(fps=12.5)
    with pytest.raises(EditorError, match="fcpx_xml"):
        export_plan(ws, plan, "fcpx_xml")


def _edl(path: Path, sep: str, *, fcm: str | None = None) -> Path:
    head = ["TITLE: ntsc", *([f"FCM: {fcm}"] if fcm else []), ""]
    body = [
        f"001  AX       V     C        00:00:01{sep}00 00:00:03{sep}00 "
        f"00:00:00{sep}00 00:00:02{sep}00",
        "* FROM CLIP NAME: a.mp4",
        # Two minutes in: drop-frame and non-drop timecode disagree by four frames here.
        f"002  AX       V     C        00:02:00{sep}04 00:02:02{sep}04 "
        f"00:00:02{sep}00 00:00:04{sep}00",
        "* FROM CLIP NAME: b.mp4",
    ]
    path.write_text("\n".join(head + body) + "\n")
    return path


@pytest.mark.parametrize("rate", [29.97, 30000 / 1001, 30.0])
def test_drop_frame_edl_reads_at_ntsc(tmp_path: Path, rate) -> None:
    raw = read_timeline(_edl(tmp_path / "df.edl", ";", fcm="DROP FRAME"), rate=rate)
    second = raw.clips[1]
    # 00:02:00;04 drop-frame is frame 3600 at 30000/1001 -> 120.12 s.
    assert second.source_start == pytest.approx(3600 * 1001 / 30000, abs=1e-6)
    assert raw.frame_rate == pytest.approx(30000 / 1001)
    if rate == 30.0:
        assert any("drop-frame" in w for w in raw.warnings)


@pytest.mark.parametrize("rate", [29.97, 30000 / 1001])
def test_non_drop_edl_reads_at_ntsc(tmp_path: Path, rate) -> None:
    raw = read_timeline(_edl(tmp_path / "ndf.edl", ":", fcm="NON-DROP FRAME"), rate=rate)
    # 00:02:00:04 non-drop is frame 3604 at 30000/1001.
    assert raw.clips[1].source_start == pytest.approx(3604 * 1001 / 30000, abs=1e-6)
    assert raw.clips[1].timeline_start == pytest.approx(60 * 1001 / 30000, abs=1e-6)


@pytest.mark.parametrize("fps", NTSC)
def test_untouched_ntsc_edl_reimports_as_keeps(ws, lib, fps) -> None:  # noqa: F811
    proj, assets = lib
    plan = hand_plan(proj, assets)
    plan.output = OutputSettings(fps=fps)
    exported, _ = export_plan(ws, plan, "edl")
    result = import_edited_timeline(ws, plan, exported, persist=False)
    v1 = [e for e in result.diff.entries if e.track == Track.V1]
    assert {e.kind for e in v1} == {DiffKind.KEEP}, result.diff.summary
