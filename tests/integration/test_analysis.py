from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_video_editor.analysis.audio import beat_analysis, estimate_tempo, onset_envelope
from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.domain.common import StageStatus, new_id
from ai_video_editor.domain.models import AudioFeatures, MediaAsset, Project, Shot, Transcript
from ai_video_editor.ingest.inventory import ingest_path
from tests.conftest import requires_ffmpeg
from tests.media_factory import make_click_track, make_video, write_srt

pytestmark = requires_ffmpeg


def _setup(ws, media_dir: Path) -> Project:
    proj = Project(id=new_id("proj"), name="p", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    return proj


@pytest.mark.parametrize("segmenter", ["scenedetect", "ffmpeg"])
def test_segments_visual_and_caching(ws, media_dir: Path, segmenter: str) -> None:
    ws.settings.segmenter = segmenter
    make_video(media_dir / "clip.mp4",
               [("red", 2.0), ("blue", 2.0), ("green", 2.0), ("yellow", 2.0)], audio="tone")
    proj = _setup(ws, media_dir)
    messages: list[str] = []
    pipeline = AnalysisPipeline(ws, progress=messages.append)
    report = pipeline.analyze_project(proj, stages=["segments", "visual"])
    assert report.errors == {}

    shots = sorted(ws.repo.list(Shot, project_id=proj.id), key=lambda s: s.index)
    starts = [s.source_start_seconds for s in shots]
    assert len(shots) == 4, starts
    for got, expected in zip(starts, [0, 2, 4, 6], strict=True):
        assert abs(got - expected) <= 0.25
    assert abs(shots[-1].source_end_seconds - 8.0) < 0.2
    for shot in shots:
        assert 0 <= shot.source_start_seconds < shot.source_end_seconds
        assert shot.quality is not None and shot.quality.sharpness and shot.quality.sharpness > 0
        assert len(shot.representative_frame_paths) == ws.settings.frames_per_shot
        assert all(Path(p).exists() for p in shot.representative_frame_paths)
        assert shot.dhash and shot.embedding_ref
    # Different colours yield distinct brightness.
    assert len({round(s.quality.brightness, 2) for s in shots if s.quality}) >= 3

    # Second run is served from cache.
    messages.clear()
    pipeline.analyze_project(proj, stages=["segments", "visual"])
    assert messages == []
    # Changing a segmentation parameter invalidates segments and visual.
    ws.settings.max_segment_seconds = 1.0
    pipeline.analyze_project(proj, stages=["segments", "visual"])
    assert any("segments" in m for m in messages) and any("visual" in m for m in messages)
    assert len(ws.repo.list(Shot, project_id=proj.id)) >= 8


def test_long_takes_are_split(ws, media_dir: Path) -> None:
    ws.settings.max_segment_seconds = 2.0
    make_video(media_dir / "long.mp4", [("red", 5.0)], audio=None)
    proj = _setup(ws, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])
    shots = ws.repo.list(Shot, project_id=proj.id)
    assert len(shots) == 3
    assert all(s.duration_seconds <= 2.0 + 1e-6 for s in shots)


def test_sidecar_transcript_links_speech_to_shots(ws, media_dir: Path) -> None:
    make_video(media_dir / "talk.mp4", [("red", 3.0), ("blue", 3.0)], audio="tone")
    write_srt(media_dir / "talk.srt", [
        (0.2, 2.5, "Hello and welcome back."),
        (3.1, 3.6, "So."),
    ])
    proj = _setup(ws, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "transcript"])
    asset = ws.repo.list(MediaAsset, project_id=proj.id)[0]
    assert asset.analysis["transcript"].status == StageStatus.COMPLETE
    assert asset.analysis["transcript"].method == "sidecar"
    transcript = ws.repo.list(Transcript, media_asset_id=asset.id)[0]
    assert [s.text for s in transcript.segments] == ["Hello and welcome back.", "So."]
    shots = sorted(ws.repo.list(Shot, media_asset_id=asset.id), key=lambda s: s.index)
    assert shots[0].transcript_text == "Hello and welcome back."
    assert shots[0].speech_ratio == pytest.approx(2.3 / 3.0, abs=0.08)
    assert shots[1].speech_ratio is not None and shots[1].speech_ratio < 0.25


def test_missing_transcriber_is_unavailable_not_fatal(ws, media_dir: Path) -> None:
    make_video(media_dir / "quiet.mp4", [("red", 1.0)], audio="tone")
    proj = _setup(ws, media_dir)
    report = AnalysisPipeline(ws).analyze_project(proj, stages=["transcript", "audio"])
    asset = ws.repo.list(MediaAsset, project_id=proj.id)[0]
    assert asset.analysis["transcript"].status == StageStatus.UNAVAILABLE
    assert "sidecar" in (asset.analysis["transcript"].error or "")
    assert asset.analysis["audio"].status == StageStatus.COMPLETE
    assert report.errors["quiet.mp4"]["transcript"]


def test_stage_failure_is_recorded_and_run_continues(ws, media_dir: Path) -> None:
    make_video(media_dir / "a.mp4", [("red", 1.0), ("blue", 1.0)])
    make_video(media_dir / "b.mp4", [("green", 1.0), ("white", 1.0)])
    proj = _setup(ws, media_dir)
    # Corrupt one file after ingest.
    (media_dir / "a.mp4").write_bytes(b"\x00" * 2048)
    report = AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])
    by_name = {a.filename: a for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    assert by_name["a.mp4"].analysis["segments"].status == StageStatus.FAILED
    assert by_name["b.mp4"].analysis["segments"].status == StageStatus.COMPLETE
    assert "a.mp4" in report.errors


def test_music_gets_beats(ws, media_dir: Path) -> None:
    make_click_track(media_dir / "beat.wav", bpm=120, seconds=12)
    proj = _setup(ws, media_dir)
    AnalysisPipeline(ws).analyze_project(proj)
    asset = ws.repo.list(MediaAsset, project_id=proj.id)[0]
    assert sorted(asset.analysis) == ["audio", "probe"]
    features = ws.repo.list(AudioFeatures, media_asset_id=asset.id)[0]
    assert features.tempo_bpm is not None and abs(features.tempo_bpm - 120) < 3
    gaps = np.diff(features.beat_times)
    assert len(features.beat_times) >= 18
    assert abs(float(np.median(gaps)) - 0.5) < 0.03
    assert Path(features.energy_curve_path or "").exists()


def test_numpy_beat_tracker_matches_click_track(ws, media_dir: Path) -> None:
    path = make_click_track(media_dir / "c.wav", bpm=100, seconds=15)
    y = ws.ffmpeg.read_audio(path, sample_rate=22050)
    env = onset_envelope(y, 22050)
    bpm, conf = estimate_tempo(env, 22050 / 512)
    assert bpm is not None and abs(bpm - 100) < 2 and conf > 0.2
    import ai_video_editor.analysis.audio as audio_mod

    original = audio_mod.has_package
    audio_mod.has_package = lambda name: False if name == "librosa" else original(name)
    try:
        bpm2, beats, onsets, method = beat_analysis(y, 22050)
    finally:
        audio_mod.has_package = original
    assert method == audio_mod.BEAT_METHOD == "numpy-dp-v2"
    assert bpm2 is not None and abs(bpm2 - 100) < 2
    gaps = np.diff(beats)
    assert abs(float(np.median(gaps)) - 0.6) < 0.03
    # Beats land on clicks (multiples of 0.6 s) within ~1 hop.
    phase = np.array([(b + 0.3) % 0.6 - 0.3 for b in beats])
    assert float(np.median(np.abs(phase))) < 0.05
    assert len(onsets) >= 20


def test_stopping_a_decode_early_is_not_an_error(ws, media_dir: Path) -> None:
    path = make_video(media_dir / "long.mp4", [("red", 3.0)], audio="tone")
    frames = ws.ffmpeg.iter_rgb_frames(path, fps=10, width=32, height=24)
    first = next(frames)
    assert first.shape == (24, 32, 3)
    frames.close()  # must not raise
    chunks = ws.ffmpeg.iter_audio_chunks(path, sample_rate=8000, chunk_seconds=0.5)
    assert next(chunks).size == 4000
    chunks.close()
