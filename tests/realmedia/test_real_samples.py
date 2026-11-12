"""The pipeline on real media: ingest, analysis accuracy, plans, renders, QA and export.

Opt-in (``pytest -m realmedia``); needs ``python scripts/fetch_sample_media.py`` first.
"""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import ai_video_editor.analysis.audio as audio_mod
from ai_video_editor.analysis import segmentation
from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import AudioFeatures, MediaAsset, MediaRole, Project, Shot
from ai_video_editor.domain.plan import Track
from ai_video_editor.domain.profile import EditDriver
from ai_video_editor.ingest.inventory import display_dimensions, ingest_path
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.rendering.ffmpeg_renderer import Renderer
from ai_video_editor.rendering.qa import run_qa
from ai_video_editor.timeline.export import export_plan
from tests.conftest import requires_ffmpeg
from tests.realmedia.conftest import need
from tests.realmedia.realdata import (
    BIKES_CUTS,
    GOLDENEYE_FLASH_CUT,
    REFERENCE_BPM,
    golden_cuts,
    make_talk,
    match,
)

pytestmark = [pytest.mark.realmedia, requires_ffmpeg]

NTSC_FILM = Fraction(24000, 1001)


def _project(ws, files: list[Path], *, role: MediaRole | None = None,
             project: Project | None = None) -> Project:
    proj = project or Project(id=new_id("proj"), name="real", media_roots=[])
    if project is None:
        ws.repo.save(proj)
    for path in files:
        report = ingest_path(ws, proj, path, role=role)
        assert not report.unreadable, report.unreadable
    return proj


def _asset(ws, proj: Project, name: str) -> MediaAsset:
    return next(a for a in ws.repo.list(MediaAsset, project_id=proj.id) if a.filename == name)


# ------------------------------------------------------------------ the samples themselves


def test_samples_match_the_manifest_hashes(samples: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "fetch_sample_media", Path(__file__).resolve().parents[2] / "scripts" /
        "fetch_sample_media.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module by name
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    assert module.main(["--dest", str(samples), "--verify-only"]) == 0


# ------------------------------------------------------------------ ingest


def test_ingest_reads_real_world_metadata(ws, samples: Path) -> None:
    names = ["goldeneye-vfr.mp4", "issue-195-aspect-ratio.mp4", "issue-134-rotate.mp4",
             "bigbuckbunny.mp4", "vtest.avi", "delayed_start.mp4", "vibe_ace.hq.ogg"]
    proj = _project(ws, need(samples, *names))
    vfr = _asset(ws, proj, "goldeneye-vfr.mp4")
    assert vfr.fps == pytest.approx(float(NTSC_FILM))  # not the 16.44 average
    assert vfr.analysis["probe"].detail["frame_rate_mode"] == "vfr"
    assert display_dimensions(_asset(ws, proj, "issue-195-aspect-ratio.mp4")) == (1024, 576)
    rotated = _asset(ws, proj, "issue-134-rotate.mp4")
    assert rotated.rotation in (90, -90) and display_dimensions(rotated) == (544, 1280)
    assert _asset(ws, proj, "bigbuckbunny.mp4").audio_channels == 6
    avi = _asset(ws, proj, "vtest.avi")
    assert (avi.fps, avi.has_audio, avi.video_codec) == (10.0, False, "msmpeg4v3")
    assert _asset(ws, proj, "delayed_start.mp4").duration_seconds == pytest.approx(0.96)
    music = _asset(ws, proj, "vibe_ace.hq.ogg")  # cover art is not a picture
    assert (music.has_video, music.role) == (False, MediaRole.MUSIC)


# ------------------------------------------------------------------ cut detection


@pytest.mark.parametrize(("stem", "nominal"), [
    ("goldeneye", NTSC_FILM), ("goldeneye-vfr", NTSC_FILM),
    ("testvideo", Fraction(30000, 1001)),
])
def test_scenedetect_segmenter_reproduces_the_golden_cuts(samples, stem, nominal) -> None:
    (path,) = need(samples, f"{stem}.mp4", f"{stem}.cuts.json")[:1]
    reference = golden_cuts(samples, stem, nominal)
    cuts = segmentation.detect_with_scenedetect(path, 27.0, 0.4)
    _tp, fp, fn, errors = match(cuts, reference, tol=1.5 / float(nominal))
    assert (fp, fn) == (0, 0), (cuts, reference)
    assert max(abs(e) for e in errors) < 0.5 / float(nominal)  # same frame


def test_ffmpeg_segmenter_on_real_trailer_cuts(ws, samples: Path) -> None:
    (path,) = need(samples, "goldeneye.mp4", "goldeneye.cuts.json")[:1]
    verified = sorted([*golden_cuts(samples, "goldeneye", NTSC_FILM), GOLDENEYE_FLASH_CUT])
    cuts = segmentation.detect_with_ffmpeg(ws.ffmpeg, path, 0.3)
    tp, fp, fn, _ = match(cuts, verified, tol=1.5 / float(NTSC_FILM))
    # Measured: 18 of 22 verified cuts, no false cut; the misses are dark, low-contrast
    # transitions. Keep a margin for FFmpeg version drift.
    assert tp / len(verified) >= 0.75 and fp <= 1, (tp, fp, fn, cuts)
    assert any(abs(c - GOLDENEYE_FLASH_CUT) < 0.05 for c in cuts)


def test_both_segmenters_on_bikes(ws, samples: Path) -> None:
    (path,) = need(samples, "bikes.mp4")
    sd = segmentation.detect_with_scenedetect(path, 27.0, 0.4)
    assert match(sd, BIKES_CUTS, 0.06)[:3] == (5, 0, 0), sd
    ff = segmentation.detect_with_ffmpeg(ws.ffmpeg, path, 0.3)
    tp, fp, _fn, _ = match(ff, BIKES_CUTS, 0.06)
    assert tp >= 4 and fp == 0, ff


def test_analysis_stage_on_vfr_gives_shots_on_real_timestamps(ws, samples: Path) -> None:
    (path,) = need(samples, "goldeneye-vfr.mp4")
    proj = _project(ws, [path])
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "visual", "audio"])
    asset = _asset(ws, proj, "goldeneye-vfr.mp4")
    shots = sorted(ws.repo.list(Shot, media_asset_id=asset.id), key=lambda s: s.index)
    assert len(shots) == 22
    assert shots[-1].source_end_seconds == pytest.approx(asset.duration_seconds)
    reference = golden_cuts(samples, "goldeneye-vfr", NTSC_FILM)
    starts = [s.source_start_seconds for s in shots[1:]]
    assert match(starts, reference, 0.07)[:3] == (21, 0, 0)
    # The audio stream ends at 82.6 s of a 120.45 s file: the tail is silence.
    features = ws.repo.list(AudioFeatures, media_asset_id=asset.id)[0]
    tail_start, tail_end = features.silence_ranges[-1]
    assert tail_start <= 82.7 and tail_end == pytest.approx(asset.duration_seconds, abs=0.01)


# ------------------------------------------------------------------ beats


@pytest.mark.parametrize("name", sorted(REFERENCE_BPM))
@pytest.mark.parametrize("tracker", ["librosa", "numpy"])
def test_tempo_of_real_music(ws, samples, monkeypatch, name, tracker) -> None:
    (path,) = need(samples, name)
    if tracker == "numpy":
        monkeypatch.setattr(audio_mod, "has_package", lambda _name: False)
    elif not audio_mod.has_package("librosa"):
        pytest.skip("librosa not installed")
    y = ws.ffmpeg.read_audio(path, sample_rate=audio_mod.BEAT_SR)
    tempo, beats, onsets, method = audio_mod.beat_analysis(y, audio_mod.BEAT_SR)
    assert method == ("librosa" if tracker == "librosa" else audio_mod.BEAT_METHOD)
    bpm = REFERENCE_BPM[name]
    assert tempo is not None and abs(tempo - bpm) / bpm < 0.03, tempo
    assert abs(60.0 / float(np.median(np.diff(beats))) - bpm) / bpm < 0.03
    assert len(onsets) > len(beats) / 2


def test_numpy_and_librosa_beats_agree_on_drums(ws, samples, monkeypatch) -> None:
    (path,) = need(samples, "choice.ogg")
    if not audio_mod.has_package("librosa"):
        pytest.skip("librosa not installed")
    y = ws.ffmpeg.read_audio(path, sample_rate=audio_mod.BEAT_SR)
    _, lib_beats, _, _ = audio_mod.beat_analysis(y, audio_mod.BEAT_SR)
    monkeypatch.setattr(audio_mod, "has_package", lambda _name: False)
    _, np_beats, _, _ = audio_mod.beat_analysis(y, audio_mod.BEAT_SR)
    lib, num = np.asarray(lib_beats), np.asarray(np_beats)
    near = np.min(np.abs(num[:, None] - lib[None, :]), axis=1) <= 0.07
    assert float(near.mean()) >= 0.85


# ------------------------------------------------------------------ plans, renders, export


@pytest.mark.slow
def test_music_montage_on_real_footage_and_music(ws, samples: Path) -> None:
    footage = need(samples, "bikes.mp4", "bigbuckbunny.mp4", "vtest.avi",
                   "issue-195-aspect-ratio.mp4")
    (music_path,) = need(samples, "vibe_ace.hq.ogg")
    proj = _project(ws, footage)
    _project(ws, [music_path], role=MediaRole.MUSIC, project=proj)
    AnalysisPipeline(ws).analyze_project(proj)
    music = _asset(ws, proj, "vibe_ace.hq.ogg")
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=12.0,
                                     music_asset_ids=[music.id], aspect_ratio="16:9",
                                     use_profile=False)).plan
    assert plan.driver == EditDriver.MUSIC
    beats = np.asarray(ws.repo.list(AudioFeatures, media_asset_id=music.id)[0].beat_times)
    cuts = [c.timeline_start_seconds for c in plan.track_clips(Track.V1)][1:]
    assert cuts and all(np.min(np.abs(beats - t)) <= 1.0 / plan.output.fps for t in cuts)

    result = Renderer(ws).render(plan, quality="draft")
    report = run_qa(ws, plan, result.output, result.settings)
    statuses = {c.name: c.status for c in report.checks}
    assert report.status != "fail", report.markdown()
    assert statuses["duration"] == "pass" and statuses["audio stream"] == "pass"
    # The rendered cuts are where the plan put them (within one frame), checked on the
    # picture itself where adjacent clips differ visibly.
    rendered = segmentation.detect_with_scenedetect(result.output, 27.0, 0.2)
    tp, _fp, _fn, errors = match(rendered, cuts, 1.0 / plan.output.fps + 1e-3)
    assert tp >= len(cuts) // 2 and all(abs(e) <= 1.0 / plan.output.fps for e in errors)

    for fmt, suffix in (("otio", ".otio"), ("fcp_xml", ".xml")):
        path, _warnings = export_plan(ws, plan, fmt)
        assert path.suffix == suffix and path.stat().st_size > 0
    import opentimelineio as otio

    timeline = otio.adapters.read_from_file(str(ws.output_path("exports",
                                                               f"{plan.id}.otio")))
    video = next(t for t in timeline.tracks if t.kind == otio.schema.TrackKind.Video)
    clips = [c for c in video if isinstance(c, otio.schema.Clip)]
    assert len(clips) == len(plan.track_clips(Track.V1))
    ET.parse(ws.output_path("exports", f"{plan.id}.xml"))  # well-formed FCP 7 XML


@pytest.mark.slow
def test_speech_plan_from_real_speech_with_a_sidecar(ws, samples: Path, tmp_path: Path
                                                     ) -> None:
    need(samples, "vtest.avi", "libri1.ogg", "bikes.mp4")
    media = tmp_path / "speech"
    media.mkdir()
    talk = make_talk(samples, media)
    proj = _project(ws, [talk, samples / "bikes.mp4"])
    AnalysisPipeline(ws).analyze_project(proj)
    asset = _asset(ws, proj, "talk.mp4")
    assert asset.analysis["transcript"].method == "sidecar"
    # 15 s, not less: a 14.5 s single sentence cannot be cut shorter, and a strict target
    # below it fails validation (reported in docs/real-media-testing.md).
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=15.0,
                                     driver=EditDriver.SPEECH, aspect_ratio="16:9",
                                     use_profile=False, use_music=False,
                                     captions=True)).plan
    v1 = plan.track_clips(Track.V1)
    assert v1 and all(c.media_asset_id == asset.id for c in v1)
    spoken = " ".join(c.rationale for c in v1)
    assert "white paint" in spoken
    result = Renderer(ws).render(plan, quality="draft")
    report = run_qa(ws, plan, result.output, result.settings)
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["loudness"] == "pass" and statuses["duration"] == "pass", \
        report.markdown()
    assert result.srt is not None and "Inverashiel" in result.srt.read_text()


@pytest.mark.slow
def test_vertical_render_of_rotated_and_anamorphic_sources(ws, samples: Path) -> None:
    files = need(samples, "issue-134-rotate.mp4", "issue-195-aspect-ratio.mp4")
    proj = _project(ws, files)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "visual"])
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.0,
                                     aspect_ratio="9:16", use_profile=False,
                                     use_music=False, driver=EditDriver.VISUAL)).plan
    result = Renderer(ws).render(plan, quality="draft")
    report = run_qa(ws, plan, result.output, result.settings)
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["resolution"] == "pass" and statuses["duration"] == "pass", \
        report.markdown()
    assert result.settings.height > result.settings.width
