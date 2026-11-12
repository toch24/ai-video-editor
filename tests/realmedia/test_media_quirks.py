"""Regressions for bugs found by running the pipeline on real sample media.

These run in the default suite on small synthetic files that reproduce each real-world
property (see docs/real-media-testing.md for the real files that exposed them).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import ai_video_editor.analysis.audio as audio_mod
from ai_video_editor.analysis import segmentation
from ai_video_editor.analysis.audio import analyze_audio, beat_analysis, onset_envelope
from ai_video_editor.analysis.pipeline import AnalysisPipeline, params_hash
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import AudioFeatures, MediaAsset, MediaRole, Project, Shot
from ai_video_editor.domain.plan import Track
from ai_video_editor.domain.profile import EditDriver
from ai_video_editor.ingest.inventory import apply_probe, display_dimensions, ingest_path
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.rendering.ffmpeg_renderer import Renderer
from ai_video_editor.rendering.qa import run_qa
from tests.conftest import requires_ffmpeg
from tests.realmedia import synth

SR = 22050


def _numpy_only(monkeypatch) -> None:
    original = audio_mod.has_package
    monkeypatch.setattr(audio_mod, "has_package",
                        lambda name: False if name == "librosa" else original(name))


def _project(ws, media_dir: Path) -> Project:
    proj = Project(id=new_id("proj"), name="quirks", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    return proj


def _asset(ws, proj: Project, name: str) -> MediaAsset:
    return next(a for a in ws.repo.list(MediaAsset, project_id=proj.id) if a.filename == name)


# ------------------------------------------------------------------ beat tracking


def _with_noise_floor(y: np.ndarray) -> np.ndarray:
    # Real mixes are never digitally silent between hits (about -50 dBFS here).
    rng = np.random.default_rng(1)
    return y + 0.003 * rng.standard_normal(y.size).astype(np.float32)


@pytest.mark.parametrize("bpm", [100.0, 128.0, 136.0, 150.0])
def test_numpy_tracker_reports_the_beat_not_the_bar_level_pulse(monkeypatch, bpm) -> None:
    # Real drum-and-bass (136 BPM) and jazz (129 BPM) tracks came out at 68 and 65 BPM:
    # the kick on beats 1 and 3 made the two-beat lag the strongest periodicity.
    _numpy_only(monkeypatch)
    y = _with_noise_floor(synth.drum_pattern(bpm, 20.0, hats=0.0))
    tempo, beats, _onsets, method = beat_analysis(y, SR)
    assert method == "numpy-dp-v2"
    assert tempo is not None and abs(tempo - bpm) / bpm < 0.03, tempo
    gaps = np.diff(beats)
    assert abs(float(np.median(gaps)) - 60.0 / bpm) < 0.02
    # Beats sit on the attacks of the hits (kick or snare), not before or between them.
    period = 60.0 / bpm
    phase = np.array([(b + period / 2) % period - period / 2 for b in beats])
    assert abs(float(np.median(phase))) < 0.02, float(np.median(phase))


@pytest.mark.parametrize("bpm", [128.0, 150.0, 165.0])
def test_numpy_tempo_with_off_beat_hi_hats_is_not_halved(monkeypatch, bpm) -> None:
    # With quiet hi-hats between the beats the beat phase is ambiguous for librosa too,
    # but the tempo must not drop to the bar-level pulse.
    _numpy_only(monkeypatch)
    tempo, _beats, _onsets, _method = beat_analysis(
        _with_noise_floor(synth.drum_pattern(bpm, 20.0, hats=0.15)), SR)
    assert tempo is not None and abs(tempo - bpm) / bpm < 0.03, tempo


def test_onset_envelope_is_the_same_when_computed_in_chunks() -> None:
    # Long music is analysed in blocks of frames instead of one huge frame matrix.
    y = synth.drum_pattern(120.0, 12.0)
    whole = onset_envelope(y, SR, chunk_frames=100_000)
    chunked = onset_envelope(y, SR, chunk_frames=37)
    assert whole.shape == chunked.shape
    np.testing.assert_allclose(whole, chunked, rtol=1e-5, atol=1e-6)


def test_beat_method_change_invalidates_cached_audio_stage(ws, monkeypatch) -> None:
    asset = MediaAsset(id=new_id("asset"), project_id="p", role=MediaRole.MUSIC, path="/m.wav",
                       filename="m.wav", size_bytes=1, mtime=0.0, content_hash="h")
    before = params_hash("audio", ws, asset)
    monkeypatch.setattr(audio_mod, "BEAT_METHOD", "numpy-dp-v999")
    assert params_hash("audio", ws, asset) != before


# ------------------------------------------------------------------ audio timeline


@requires_ffmpeg
def test_audio_that_starts_late_is_decoded_on_the_file_timeline(ws, media_dir: Path) -> None:
    # Camera files often start their audio stream after the video; raw PCM decoding used
    # to drop that gap, shifting silences, onsets and beats earlier by the offset.
    path = synth.late_audio_video(media_dir / "late.mp4", offset=1.0)
    y = ws.ffmpeg.read_audio(path, sample_rate=8000)
    loud = np.nonzero(np.abs(y) > 0.3)[0] / 8000.0
    assert loud.size and abs(float(loud[0]) - 1.0) < 0.05, loud[:3]
    # The next click (0.5 s later in the stream) lands at 1.5 s of file time.
    second = loud[loud > loud[0] + 0.2]
    assert abs(float(second[0]) - 1.5) < 0.05


@requires_ffmpeg
def test_audio_shorter_than_video_marks_the_tail_silent(ws, media_dir: Path) -> None:
    synth.short_audio_video(media_dir / "short_audio.mp4", video_seconds=4.0,
                            audio_seconds=2.0)
    proj = _project(ws, media_dir)
    asset = _asset(ws, proj, "short_audio.mp4")
    features = analyze_audio(ws.ffmpeg, ws.asset_file(asset), asset, with_beats=False,
                             curve_path=ws.cache_path("audio", "x.npy"))
    assert features.silence_ranges, features
    start, end = features.silence_ranges[-1]
    assert abs(start - 2.0) < 0.15 and abs(end - asset.duration_seconds) < 0.05
    assert any("audio ends" in note for note in features.notes)


# ------------------------------------------------------------------ probe facts


def _probe_json(video: dict, audio: dict | None = None) -> dict:
    streams = [{"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 544,
                **video}]
    if audio is not None:
        streams.append({"codec_type": "audio", "codec_name": "aac", **audio})
    return {"streams": streams, "format": {"duration": "120.45"}}


def _blank_asset() -> MediaAsset:
    return MediaAsset(id=new_id("asset"), project_id="p", path="/x.mp4", filename="x.mp4",
                      size_bytes=1, mtime=0.0)


def test_variable_frame_rate_uses_the_nominal_rate_not_the_average() -> None:
    # goldeneye-vfr.mp4: avg_frame_rate 540000/32851 (16.44), r_frame_rate 24000/1001.
    asset = _blank_asset()
    facts = apply_probe(asset, _probe_json(
        {"avg_frame_rate": "540000/32851", "r_frame_rate": "24000/1001"}))
    assert asset.fps == pytest.approx(24000 / 1001)
    assert facts["frame_rate_mode"] == "vfr"
    assert facts["avg_frame_rate"] == pytest.approx(540000 / 32851, rel=1e-6)


@pytest.mark.parametrize(("avg", "r", "expected"), [
    ("30000/1001", "30000/1001", 30000 / 1001),  # ordinary NTSC
    ("25/1", "25/1", 25.0),
    ("10/1", "10/1", 10.0),  # non-standard but constant: keep it
    ("2997/100", "90000/1", 30000 / 1001),  # phone VFR: timebase-like r, near-standard avg
    ("1789/60", "1000/1", 30000 / 1001),  # Matroska VFR (r = 1000 fps timebase)
])
def test_frame_rate_selection(avg: str, r: str, expected: float) -> None:
    asset = _blank_asset()
    apply_probe(asset, _probe_json({"avg_frame_rate": avg, "r_frame_rate": r}))
    assert asset.fps == pytest.approx(expected, rel=1e-6)


def test_probe_facts_record_aspect_field_order_and_streams() -> None:
    asset = _blank_asset()
    facts = apply_probe(asset, {
        "streams": [
            {"codec_type": "video", "width": 704, "height": 576, "avg_frame_rate": "25/1",
             "sample_aspect_ratio": "16:11", "field_order": "tt", "start_time": "0.040"},
            {"codec_type": "audio", "channels": 2, "sample_rate": "48000",
             "start_time": "0.000"},
            {"codec_type": "audio", "channels": 1, "sample_rate": "48000"},
        ],
        "format": {"duration": "10.0"},
    })
    assert facts["sample_aspect_ratio"] == "16:11"
    assert (facts["display_width"], facts["display_height"]) == (1024, 576)
    assert facts["field_order"] == "tt" and facts["interlaced"] is True
    assert facts["audio_streams"] == 2
    asset.analysis["probe"] = asset.analysis.get("probe") or _complete(facts)
    assert display_dimensions(asset) == (1024, 576)


def _complete(facts: dict):
    from ai_video_editor.domain.common import StageResult, StageStatus

    return StageResult(status=StageStatus.COMPLETE, method="ffprobe", detail=facts)


def test_display_dimensions_rotate_after_applying_the_pixel_aspect() -> None:
    asset = _blank_asset()
    facts = apply_probe(asset, _probe_json({
        "avg_frame_rate": "25/1", "width": 704, "height": 576, "sample_aspect_ratio": "16:11",
        "side_data_list": [{"rotation": -90}]}))
    asset.analysis["probe"] = _complete(facts)
    assert display_dimensions(asset) == (576, 1024)


# ------------------------------------------------------------------ pictures


@requires_ffmpeg
def test_anamorphic_frames_are_sampled_at_their_display_aspect(ws, media_dir: Path) -> None:
    synth.anamorphic_video(media_dir / "pal_16x9.mp4")
    proj = _project(ws, media_dir)
    asset = _asset(ws, proj, "pal_16x9.mp4")
    assert display_dimensions(asset) == (1024, 576)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "visual"])
    shot = ws.repo.list(Shot, media_asset_id=asset.id)[0]
    import cv2

    frame = cv2.imread(shot.representative_frame_paths[0])
    w = ws.settings.frame_width
    assert frame.shape[:2] == (round(w * 576 / 1024 / 2) * 2, w), frame.shape
    out = ws.ffmpeg.extract_frame(ws.asset_file(asset), 1.0, media_dir / "f.jpg", width=320)
    assert cv2.imread(str(out)).shape[:2] == (180, 320)


@requires_ffmpeg
def test_extract_frame_inside_the_last_gop_of_mpegts(ws, media_dir: Path) -> None:
    # Input seeking into the last GOP of a transport stream decodes nothing.
    path = synth.long_gop_ts(media_dir / "cam.ts", seconds=4.0)
    out = ws.ffmpeg.extract_frame(path, 2.0, media_dir / "frame.jpg", width=160)
    assert out.exists() and out.stat().st_size > 0


@requires_ffmpeg
def test_interlaced_footage_still_gets_its_cuts(ws, media_dir: Path) -> None:
    # OpenCV 5's bundled decoder hands PySceneDetect all-black frames for interlaced
    # MPEG-2, so no cut was ever found; the run must notice and use ffmpeg instead.
    path = synth.interlaced_cut_video(media_dir / "dv.mpg")
    ws.settings.segmenter = "auto"
    segments, method = segmentation.segment_media(ws.ffmpeg, path, 4.0, ws.settings)
    assert len(segments) == 2, (segments, method)
    assert abs(segments[1].start - 2.0) < 0.1


def test_decode_watcher_flags_only_unchanging_decodes() -> None:
    watcher = segmentation.DecodeWatcher()
    stale = np.full((4, 4, 3), 14, np.uint8)  # the stuck buffer need not be black
    for _ in range(3):
        watcher.process_frame(0, stale.copy())
    assert watcher.constant and watcher.frames == 3
    changed = stale.copy()
    changed[0, 0, 0] = 15
    watcher.process_frame(0, changed)
    assert not watcher.constant


@requires_ffmpeg
def test_interlaced_cuts_are_found_after_other_opencv_work(ws, media_dir: Path) -> None:
    # After OpenCV has decoded or written anything, the stuck buffer is no longer black.
    import cv2

    cv2.imwrite(str(media_dir / "x.png"), np.full((8, 8, 3), 90, np.uint8))
    path = synth.interlaced_cut_video(media_dir / "dv.mpg")
    ws.settings.segmenter = "scenedetect"
    segments, _method = segmentation.segment_media(ws.ffmpeg, path, 4.0, ws.settings)
    assert len(segments) == 2 and abs(segments[1].start - 2.0) < 0.1


# ------------------------------------------------------------------ QA


@requires_ffmpeg
@pytest.mark.slow
def test_qa_warns_about_frozen_picture(ws, media_dir: Path) -> None:
    synth.frozen_then_moving(media_dir / "still.mp4", frozen=8.0, moving=0.5)
    proj = _project(ws, media_dir)
    ws.settings.segmenter = "none"
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "visual"])
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=6.0,
                                     aspect_ratio="16:9", use_profile=False,
                                     use_music=False, driver=EditDriver.VISUAL)).plan
    clips = plan.track_clips(Track.V1)
    frozen_in_plan = sum(max(0.0, min(c.source_end_seconds, 8.0) - c.source_start_seconds)
                         for c in clips)
    assert frozen_in_plan >= 2.5, clips
    result = Renderer(ws).render(plan, quality="draft")
    report = run_qa(ws, plan, result.output, result.settings)
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["frozen picture"] == "warn", report.markdown()
    assert report.frozen_segments and report.frozen_segments[0][1] > 2.0


@requires_ffmpeg
def test_audio_features_for_late_audio_have_a_leading_silence(ws, media_dir: Path) -> None:
    synth.late_audio_video(media_dir / "late.mp4", offset=1.0, click_period=0.25)
    proj = _project(ws, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["audio"])
    asset = _asset(ws, proj, "late.mp4")
    features = ws.repo.list(AudioFeatures, media_asset_id=asset.id)[0]
    assert features.silence_ranges and features.silence_ranges[0][0] == 0.0
    assert abs(features.silence_ranges[0][1] - 1.0) < 0.15, features.silence_ranges


@requires_ffmpeg
@pytest.mark.slow
def test_qa_does_not_flag_silence_from_footage_without_sound(ws, media_dir: Path) -> None:
    # Real footage often has no audio stream (vtest.avi, bikes.mp4): a visual edit with no
    # music is silent there by design, not because the render lost audio.
    from tests.media_factory import make_video

    make_video(media_dir / "a_sound.mp4", [("red", 3.0)], audio="tone",
               creation_time="2024-06-01T10:00:00Z")
    make_video(media_dir / "b_mute.mp4", [("blue", 3.0), ("green", 3.0), ("white", 3.0)],
               audio=None, creation_time="2024-06-01T10:01:00Z")
    proj = _project(ws, media_dir)
    AnalysisPipeline(ws).analyze_project(proj)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.0,
                                     aspect_ratio="16:9", use_profile=False,
                                     use_music=False, driver=EditDriver.VISUAL)).plan
    mute = _asset(ws, proj, "b_mute.mp4")
    mute_time = sum(c.timeline_duration for c in plan.track_clips(Track.V1)
                    if c.media_asset_id == mute.id)
    assert mute_time >= 2.2, plan.track_clips(Track.V1)
    result = Renderer(ws).render(plan, quality="draft")
    report = run_qa(ws, plan, result.output, result.settings)
    statuses = {c.name: c.status for c in report.checks}
    assert report.silences, "the mute clip should be measured as silent"
    assert statuses["silence"] == "pass", report.markdown()
    assert statuses["loudness"] == "pass", report.markdown()


@requires_ffmpeg
def test_reingest_upgrades_old_probe_records_and_reruns_affected_stages(ws, media_dir: Path
                                                                         ) -> None:
    # Assets catalogued before the probe facts existed must pick them up on the next
    # ingest without losing their analysis, and stages that depend on them must re-run.
    from ai_video_editor.domain.common import StageResult, StageStatus

    synth.anamorphic_video(media_dir / "pal.mp4")
    proj = _project(ws, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "visual"])
    asset = _asset(ws, proj, "pal.mp4")
    fresh_visual = params_hash("visual", ws, asset)
    # What an older version stored: no probe facts.
    asset.analysis["probe"] = StageResult(status=StageStatus.COMPLETE, method="ffprobe")
    ws.repo.save(asset)
    assert params_hash("visual", ws, asset) != fresh_visual
    report = ingest_path(ws, proj, media_dir)
    assert [Path(u).name for u in report.updated] == ["pal.mp4"]
    upgraded = _asset(ws, proj, "pal.mp4")
    assert display_dimensions(upgraded) == (1024, 576)
    assert upgraded.stage_complete("segments") and upgraded.stage_complete("visual")
    assert params_hash("visual", ws, upgraded) == fresh_visual
    # A second ingest is a no-op again.
    assert ingest_path(ws, proj, media_dir).unchanged
