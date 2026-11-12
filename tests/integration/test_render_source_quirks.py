"""Render regressions for source quirks found on real media (docs/real-media-testing.md).

Anamorphic pixels, audio that starts after the picture, and a clip starting inside the
last GOP of an MPEG-TS file. Each source is a small synthetic stand-in.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import MediaAsset, Project
from ai_video_editor.domain.plan import EditPlan, OutputSettings, PlanClip, PlannerInfo
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.rendering.ffmpeg_renderer import Renderer
from tests.conftest import requires_ffmpeg
from tests.realmedia import synth

pytestmark = [requires_ffmpeg, pytest.mark.slow]


def _ingest(ws, media_dir: Path) -> tuple[Project, MediaAsset]:
    proj = Project(id=new_id("proj"), name="q", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    [asset] = ws.repo.list(MediaAsset, project_id=proj.id)
    return proj, asset


def _one_clip_plan(proj: Project, asset: MediaAsset, start: float, end: float, *,
                   width: int, height: int) -> EditPlan:
    clip = PlanClip(id="c0", media_asset_id=asset.id, source_start_seconds=start,
                    source_end_seconds=end, timeline_start_seconds=0.0)
    return EditPlan(id=new_id("plan"), project_id=proj.id,
                    planner=PlannerInfo(name="test", version="1"), driver=EditDriver.VISUAL,
                    ordering=Ordering.FREE, target_duration_seconds=end - start,
                    output=OutputSettings(width=width, height=height, fps=25.0),
                    clips=[clip])


def _frame(path: Path, at: float, width: int, height: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at}", "-i", str(path),
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


def test_anamorphic_source_is_rendered_at_its_display_shape(ws, media_dir: Path) -> None:
    # 704x576 with SAR 16:11 displays as 1024x576 (16:9): a 16:9 crop must keep the whole
    # picture. Treated as square pixels (1.22:1) the crop cut ~31% of the height, so the
    # red band over the top 20% of the picture all but vanished.
    synth.ffmpeg("-f", "lavfi", "-i", "color=c=blue:s=704x576:r=25:d=2",
                 "-vf", "drawbox=x=0:y=0:w=704:h=115:color=red:t=fill,setsar=16/11",
                 "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                 str(media_dir / "pal.mp4"))
    proj, asset = _ingest(ws, media_dir)
    plan = _one_clip_plan(proj, asset, 0.0, 1.0, width=320, height=180)
    out = Renderer(ws).render(plan, quality="draft").output
    frame = _frame(out, 0.5, 320, 180).astype(int)
    red_rows = np.mean((frame[:, 160, 0] > 150) & (frame[:, 160, 2] < 100))
    assert abs(red_rows - 0.2) < 0.03, red_rows


def test_late_starting_source_audio_stays_in_sync(ws, media_dir: Path) -> None:
    # Audio starts 1.0 s into the file (clicks at 1.0, 1.5, 2.0 ... file time). A clip from
    # 0.25 s must carry its first click at 0.75 s, not at 0 s.
    synth.late_audio_video(media_dir / "late.mp4", offset=1.0, audio_seconds=3.0,
                           video_seconds=4.0, click_period=0.5)
    proj, asset = _ingest(ws, media_dir)
    plan = _one_clip_plan(proj, asset, 0.25, 3.25, width=160, height=120)
    plan.output.loudness_target_lufs = None
    out = Renderer(ws).render(plan, quality="draft").output
    y = ws.ffmpeg.read_audio(out, sample_rate=8000)
    loud = np.flatnonzero(np.abs(y) > 0.1 * np.abs(y).max())
    first = loud[0] / 8000
    assert abs(first - 0.75) < 0.05, first


def test_clip_inside_the_last_gop_of_a_transport_stream_renders(ws, media_dir: Path) -> None:
    # Input seeking into the last GOP of an MPEG-TS decodes nothing yet exits 0; the empty
    # intermediate then failed assembly with "End of file".
    synth.long_gop_ts(media_dir / "cam.m2ts", seconds=4.0)
    proj, asset = _ingest(ws, media_dir)
    plan = _one_clip_plan(proj, asset, 0.25, 2.25, width=160, height=120)
    result = Renderer(ws).render(plan, quality="draft")
    duration = float(ws.ffmpeg.probe(result.output)["format"]["duration"])
    assert abs(duration - 2.0) < 0.1, duration
