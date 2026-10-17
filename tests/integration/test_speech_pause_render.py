"""End to end: real audio silence + subtitle timings -> tightened plan -> rendered draft."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ai_video_editor.analysis.audio import loudness_curve, silence_ranges
from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import AudioFeatures, MediaAsset, Project
from ai_video_editor.domain.plan import Track
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.rendering.ffmpeg_renderer import Renderer
from ai_video_editor.rendering.qa import run_qa
from tests.conftest import requires_ffmpeg
from tests.media_factory import write_srt

pytestmark = requires_ffmpeg

# Tone where someone speaks, digital silence in between (a 1.8 s pause at 2.5-4.3 s).
SPOKEN = [(0.5, 2.5), (4.3, 7.5), (9.0, 11.0)]


def make_talk(path: Path, seconds: float = 12.0) -> Path:
    voiced = "+".join(f"between(t,{a},{b})" for a, b in SPOKEN)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=blue:s=320x240:r=25:d={seconds}",
        "-f", "lavfi", "-i", f"aevalsrc='({voiced})*0.5*sin(2*PI*330*t)':s=48000:d={seconds}",
        "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-shortest", str(path),
    ], check=True)
    return path


def test_rendered_draft_has_no_long_internal_pause(ws, media_dir: Path) -> None:
    make_talk(media_dir / "talk.mp4")
    # Subtitle cues run on through the pause, as captions often do.
    write_srt(media_dir / "talk.srt", [(0.5, 4.0, "Welcome back to the channel."),
                                        (4.0, 7.5, "Today we are cooking noodles."),
                                        (9.0, 11.0, "First boil the water.")])
    proj = Project(id=new_id("proj"), name="cooking", content_tags=["tutorial"],
                   media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj)
    (asset,) = ws.repo.list(MediaAsset, project_id=proj.id)
    (features,) = ws.repo.list(AudioFeatures, media_asset_id=asset.id)
    assert any(a <= 2.7 and b >= 4.1 for a, b in features.silence_ranges)

    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.3,
                                     use_profile=False, use_music=False)).plan
    note = next(n for n in plan.notes if "pause tightening" in n)
    assert "removed 1 pause(s)" in note and "speech timing from silence" in note
    v1 = plan.track_clips(Track.V1)
    assert len(v1) == 3
    result = Renderer(ws).render(plan, quality="draft")
    report = run_qa(ws, plan, result.output, result.settings)
    assert {c.name: c.status for c in report.checks}["duration"] == "pass", report.markdown()

    # In the render, no silence inside the program is longer than the kept pause plus
    # the analysis hop (the 1.8 s pause is gone; the 1.5 s gap between units was cut
    # with the default lead-in and tail).
    curve = loudness_curve(ws.ffmpeg, result.output)
    quiet = silence_ranges(curve, 0.1, threshold_db=-50.0, min_seconds=0.3)
    program = plan.program_duration
    inner = [(a, b) for a, b in quiet if a > 0.3 and b < program - 0.3]
    assert all(b - a <= 0.8 + 0.2 for a, b in inner), inner
    assert program == pytest.approx(sum(c.timeline_duration for c in v1))
