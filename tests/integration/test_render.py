from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import MediaAsset, MediaRole, Project
from ai_video_editor.domain.plan import PlanClip, PlanTransition, Track
from ai_video_editor.domain.profile import EditDriver
from ai_video_editor.errors import PlanValidationError
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan, save_plan
from ai_video_editor.rendering.ffmpeg_renderer import Renderer, atempo_chain, frame_span
from ai_video_editor.rendering.qa import run_qa, write_qa
from tests.conftest import requires_ffmpeg
from tests.media_factory import COLORS, make_click_track, make_video, write_srt

pytestmark = [requires_ffmpeg, pytest.mark.slow]


@pytest.fixture
def footage(ws, media_dir: Path):
    for i in range(6):
        make_video(media_dir / f"clip{i}.mp4", [(COLORS[i], 4.0)], size=(320, 240),
                   creation_time=f"2024-06-01T10:0{i}:00Z")
    make_click_track(media_dir / "music.wav", bpm=120, seconds=30)
    proj = Project(id=new_id("proj"), name="render", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "visual", "audio"])
    music = next(a for a in ws.repo.list(MediaAsset, project_id=proj.id)
                 if a.role == MediaRole.MUSIC)
    return proj, music


def probe_duration(ws, path: Path) -> float:
    return float(ws.ffmpeg.probe(path)["format"]["duration"])


def test_music_plan_renders_and_passes_qa(ws, footage) -> None:
    proj, music = footage
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.0,
                                     music_asset_ids=[music.id], aspect_ratio="16:9",
                                     use_profile=False)).plan
    assert plan.driver == EditDriver.MUSIC
    result = Renderer(ws).render(plan, quality="draft")
    assert result.output.exists()
    assert result.settings.width == 960 and result.settings.height == 540
    report = run_qa(ws, plan, result.output, result.settings)
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["video stream"] == "pass" and statuses["audio stream"] == "pass"
    assert statuses["duration"] == "pass", report.markdown()
    assert statuses["resolution"] == "pass"
    assert report.metrics["integrated_lufs"] is not None  # the music is audible
    json_path, md_path = write_qa(report, result.output)
    assert json_path.exists() and md_path.exists()
    assert result.output.with_suffix(".plan.json").exists()

    # A second render reuses every clip intermediate.
    again = Renderer(ws).render(plan, quality="draft")
    assert again.intermediates_rendered == 0 and again.intermediates_reused >= len(
        plan.track_clips(Track.V1))


def test_transitions_speed_and_overlays_keep_exact_duration(ws, footage) -> None:
    proj, music = footage
    clips_assets = sorted((a for a in ws.repo.list(MediaAsset, project_id=proj.id)
                           if a.role == MediaRole.FOOTAGE), key=lambda a: a.filename)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.0,
                                     use_profile=False, music_asset_ids=[])).plan
    a, b, c, d = clips_assets[:4]
    plan.clips = [
        PlanClip(id="c1", media_asset_id=a.id, source_start_seconds=0.5, source_end_seconds=3.0,
                 timeline_start_seconds=0.0),
        PlanClip(id="c2", media_asset_id=b.id, source_start_seconds=0.0, source_end_seconds=3.0,
                 timeline_start_seconds=2.0,
                 transition_in=PlanTransition(type="crossfade", duration_seconds=0.5)),
        PlanClip(id="c3", media_asset_id=c.id, source_start_seconds=0.0, source_end_seconds=4.0,
                 timeline_start_seconds=5.0, speed=2.0,
                 transition_in=PlanTransition(type="dip_to_black", duration_seconds=0.4)),
        PlanClip(id="o1", track=Track.V2, media_asset_id=d.id, source_start_seconds=1.0,
                 source_end_seconds=2.0, timeline_start_seconds=3.0, use_source_audio=False),
        PlanClip(id="m1", track=Track.M1, media_asset_id=music.id, source_start_seconds=0.0,
                 source_end_seconds=7.0, timeline_start_seconds=0.0, gain_db=-6,
                 fade_out_seconds=1.0),
    ]
    plan.target_duration_seconds = 7.0
    plan.output.fade_out_seconds = 0.5
    save_plan(ws, plan)
    result = Renderer(ws).render(plan, quality="draft")
    assert plan.program_duration == pytest.approx(7.0)
    assert probe_duration(ws, result.output) == pytest.approx(7.0, abs=0.08)
    report = run_qa(ws, plan, result.output, result.settings)
    assert report.status in ("pass", "warn")
    assert {c.name: c.status for c in report.checks}["duration"] == "pass"

    def rgb(t: float) -> np.ndarray:
        frames = ws.ffmpeg.iter_rgb_frames(result.output, fps=25, width=16, height=12, start=t,
                                           duration=0.1)
        frame = next(frames)
        frames.close()
        return frame.reshape(-1, 3).mean(axis=0)

    expected = {1.0: (255, 0, 0), 3.5: (255, 255, 0), 4.5: (0, 0, 255), 6.0: (0, 128, 0)}
    for t, color in expected.items():
        assert np.abs(rgb(t) - np.array(color)).max() < 60, (t, rgb(t))
    assert rgb(4.98).max() < 60  # inside the dip to black


def test_crossfade_after_joined_cuts_and_dip_renders(ws, footage) -> None:
    """A crossfade whose outgoing side is a concat of earlier clips (or a dip) must render."""
    proj, _ = footage
    a, b, c, d, e = sorted((x for x in ws.repo.list(MediaAsset, project_id=proj.id)
                            if x.role == MediaRole.FOOTAGE), key=lambda x: x.filename)[:5]
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.0,
                                     use_profile=False, use_music=False)).plan
    plan.clips = [
        PlanClip(id="c1", media_asset_id=a.id, source_start_seconds=0.0, source_end_seconds=2.0,
                 timeline_start_seconds=0.0),
        PlanClip(id="c2", media_asset_id=b.id, source_start_seconds=0.0, source_end_seconds=2.0,
                 timeline_start_seconds=2.0),
        PlanClip(id="c3", media_asset_id=c.id, source_start_seconds=0.0, source_end_seconds=2.0,
                 timeline_start_seconds=3.5,
                 transition_in=PlanTransition(type="crossfade", duration_seconds=0.5)),
        PlanClip(id="c4", media_asset_id=d.id, source_start_seconds=0.0, source_end_seconds=2.0,
                 timeline_start_seconds=5.5,
                 transition_in=PlanTransition(type="dip_to_black", duration_seconds=0.4)),
        PlanClip(id="c5", media_asset_id=e.id, source_start_seconds=0.0, source_end_seconds=2.0,
                 timeline_start_seconds=7.0,
                 transition_in=PlanTransition(type="crossfade", duration_seconds=0.5)),
    ]
    plan.target_duration_seconds = 9.0
    save_plan(ws, plan)
    result = Renderer(ws).render(plan, quality="draft")
    assert plan.program_duration == pytest.approx(9.0)
    assert probe_duration(ws, result.output) == pytest.approx(9.0, abs=0.08)


def test_speech_plan_with_captions_and_ducked_music(ws, media_dir: Path, tmp_path: Path) -> None:
    make_video(media_dir / "talk.mp4", [("blue", 6.0), ("red", 6.0)], size=(320, 240),
               creation_time="2024-06-01T09:00:00Z")
    write_srt(media_dir / "talk.srt", [(0.5, 2.5, "Welcome back to the channel."),
                                        (3.0, 5.0, "Today we are cooking noodles."),
                                        (7.0, 9.5, "First boil the water.")])
    make_video(media_dir / "broll_noodles.mp4", [("yellow", 5.0)], size=(320, 240), audio=None,
               creation_time="2024-06-01T09:30:00Z")
    make_click_track(media_dir / "bed.wav", bpm=100, seconds=20)
    proj = Project(id=new_id("proj"), name="vlog", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.0,
                                     captions=True, burn_in_captions=True,
                                     use_profile=False)).plan
    assert plan.driver in (EditDriver.SPEECH, EditDriver.MIXED)
    result = Renderer(ws).render(plan, quality="draft")
    assert result.srt is not None and result.srt.exists()
    srt = result.srt.read_text()
    assert "Welcome back" in srt and "-->" in srt
    report = run_qa(ws, plan, result.output, result.settings)
    assert {c.name: c.status for c in report.checks}["duration"] == "pass", report.markdown()


def test_refuses_invalid_plan(ws, footage) -> None:
    proj, _ = footage
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=6.0,
                                     use_profile=False, music_asset_ids=[])).plan
    plan.clips[0].source_end_seconds = 999.0
    with pytest.raises(PlanValidationError):
        Renderer(ws).render(plan)


def test_helpers() -> None:
    assert atempo_chain(1.0) == ""
    assert atempo_chain(4.0) == "atempo=2,atempo=2"
    assert atempo_chain(0.25) == "atempo=0.5,atempo=0.5"
    assert atempo_chain(3.0) == "atempo=2,atempo=1.5"
    assert frame_span(0.0, 1.0, 25) == 25
    # Frame-grid rounding never accumulates drift across consecutive clips.
    edges = [0.0, 0.33, 0.71, 1.29, 2.0]
    assert sum(frame_span(a, b, 30) for a, b in itertools.pairwise(edges)) == 60
