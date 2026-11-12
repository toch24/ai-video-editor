"""Regression tests for the platform review findings (ingest, analysis, config, providers)."""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from ai_video_editor.analysis import audio as audio_mod
from ai_video_editor.analysis.pipeline import AnalysisPipeline
from ai_video_editor.config import load_settings
from ai_video_editor.domain.common import StageStatus, new_id
from ai_video_editor.domain.models import (
    AssetStatus,
    AudioFeatures,
    MediaAsset,
    Project,
    Shot,
    Transcript,
)
from ai_video_editor.errors import PathNotAllowedError
from ai_video_editor.ingest.inventory import ingest_path
from ai_video_editor.planning.providers.local_openai import LocalOpenAICompatibleProvider
from tests.conftest import requires_ffmpeg
from tests.media_factory import make_tone, make_video, write_srt


def _project(ws, root: Path) -> Project:
    proj = Project(id=new_id("proj"), name="p", media_roots=[str(root.resolve())])
    ws.repo.save(proj)
    return proj


def _asset(ws, proj: Project, name: str) -> MediaAsset:
    return next(a for a in ws.repo.list(MediaAsset, project_id=proj.id) if a.filename == name)


# --------------------------------------------------------- security-symlink-aborts-analysis


@requires_ffmpeg
def test_symlink_outside_roots_is_refused_and_does_not_abort_analysis(
    ws, media_dir: Path, tmp_path: Path
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    make_video(elsewhere / "b.mp4", [("blue", 1.0)])
    make_video(media_dir / "a.mp4", [("red", 1.0)])
    (media_dir / "0_linked.mp4").symlink_to(elsewhere / "b.mp4")
    proj = _project(ws, media_dir)

    report = ingest_path(ws, proj, media_dir)

    linked = _asset(ws, proj, "0_linked.mp4")
    assert linked.status == AssetStatus.UNREADABLE
    assert "outside" in (linked.error_details or "")
    assert linked.content_hash is None  # the outside file was never read
    assert [Path(p).name for p in report.unreadable] == ["0_linked.mp4"]

    analysis = AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])
    assert "a.mp4" in analysis.results


@requires_ffmpeg
def test_analysis_survives_an_asset_whose_path_left_the_roots(ws, media_dir: Path) -> None:
    make_video(media_dir / "a.mp4", [("red", 1.0)])
    make_video(media_dir / "z.mp4", [("blue", 1.0)])
    proj = _project(ws, media_dir)
    ingest_path(ws, proj, media_dir)
    # A link is retargeted after ingest: a.mp4 now resolves outside the roots.
    a = _asset(ws, proj, "a.mp4")
    ws.repo.save(a.model_copy(update={"path": str(media_dir.parent / "gone" / "a.mp4")}))

    with pytest.raises(PathNotAllowedError):
        ws.asset_file(_asset(ws, proj, "a.mp4"))
    analysis = AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])

    assert "z.mp4" in analysis.results
    assert _asset(ws, proj, "a.mp4").status == AssetStatus.UNREADABLE
    assert "a.mp4" in analysis.errors


# ------------------------------------------------- integrity-missing-asset-never-recovers


@requires_ffmpeg
def test_missing_asset_recovers_when_the_file_returns(ws, media_dir: Path, tmp_path: Path) -> None:
    make_video(media_dir / "a.mp4", [("red", 1.0)])
    proj = _project(ws, media_dir)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])

    away = tmp_path / "away.mp4"
    (media_dir / "a.mp4").rename(away)  # rename keeps size and mtime
    assert ingest_path(ws, proj, media_dir).missing
    assert _asset(ws, proj, "a.mp4").status == AssetStatus.MISSING

    away.rename(media_dir / "a.mp4")
    ingest_path(ws, proj, media_dir)

    recovered = _asset(ws, proj, "a.mp4")
    assert recovered.status == AssetStatus.OK and recovered.error_details is None
    assert [a.filename for a in ws.assets(proj.id, usable_only=True)] == ["a.mp4"]
    # Same size and mtime: the earlier analysis still describes the file.
    assert ws.repo.list(Shot, media_asset_id=recovered.id)


@requires_ffmpeg
def test_analyze_marked_missing_asset_recovers_on_reingest(
    ws, media_dir: Path, tmp_path: Path
) -> None:
    make_video(media_dir / "a.mp4", [("red", 1.0)])
    proj = _project(ws, media_dir)
    ingest_path(ws, proj, media_dir)
    away = tmp_path / "away.mp4"
    (media_dir / "a.mp4").rename(away)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments"])  # sets MISSING itself
    assert _asset(ws, proj, "a.mp4").status == AssetStatus.MISSING
    away.rename(media_dir / "a.mp4")

    ingest_path(ws, proj, media_dir)

    assert _asset(ws, proj, "a.mp4").status == AssetStatus.OK


# ------------------------------------------------ integrity-stale-shots-after-file-change


@requires_ffmpeg
def test_changed_file_drops_derived_shots_and_transcript(ws, media_dir: Path) -> None:
    make_video(media_dir / "talk.mp4", [("red", 2.0), ("blue", 2.0)])
    write_srt(media_dir / "talk.srt", [(0.2, 1.5, "old words")])
    proj = _project(ws, media_dir)
    ingest_path(ws, proj, media_dir)
    AnalysisPipeline(ws).analyze_project(proj, stages=["segments", "transcript", "audio"])
    asset = _asset(ws, proj, "talk.mp4")
    assert ws.repo.list(Shot, media_asset_id=asset.id)
    assert ws.repo.list(Transcript, media_asset_id=asset.id)
    assert ws.repo.list(AudioFeatures, media_asset_id=asset.id)

    make_video(media_dir / "talk.mp4", [("green", 1.0)])  # replaced by a shorter export
    report = ingest_path(ws, proj, media_dir)

    assert len(report.updated) == 1
    asset = _asset(ws, proj, "talk.mp4")
    assert asset.analysis.get("segments") is None
    assert ws.repo.list(Shot, media_asset_id=asset.id) == []
    assert ws.repo.list(Transcript, media_asset_id=asset.id) == []
    assert ws.repo.list(AudioFeatures, media_asset_id=asset.id) == []


# ------------------------------------------- integrity-transcript-cache-ignores-sidecar


@requires_ffmpeg
def test_editing_a_sidecar_invalidates_the_cached_transcript(ws, media_dir: Path) -> None:
    make_video(media_dir / "talk.mp4", [("red", 2.0)])
    srt = write_srt(media_dir / "talk.srt", [(0.2, 1.5, "first draft")])
    proj = _project(ws, media_dir)
    ingest_path(ws, proj, media_dir)
    messages: list[str] = []
    pipeline = AnalysisPipeline(ws, progress=messages.append)
    pipeline.analyze_project(proj, stages=["transcript"])
    asset = _asset(ws, proj, "talk.mp4")
    assert asset.analysis["transcript"].status == StageStatus.COMPLETE

    write_srt(srt, [(0.2, 1.5, "corrected and much longer text")])
    messages.clear()
    pipeline.analyze_project(proj, stages=["transcript"])

    assert messages == ["talk.mp4: transcript"]  # not served from the cache
    transcript = ws.repo.list(Transcript, media_asset_id=asset.id)[-1]
    assert "corrected" in transcript.segments[0].text

    # Unchanged sidecar: cached again.
    messages.clear()
    pipeline.analyze_project(proj, stages=["transcript"])
    assert messages == []


# ------------------------------------------------------ security-beat-audio-unbounded


@requires_ffmpeg
def test_beat_guard_uses_measured_length_and_bounds_the_decode(
    ws, media_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_tone(media_dir / "song.wav", 3.0)
    proj = _project(ws, media_dir)
    ingest_path(ws, proj, media_dir)
    asset = _asset(ws, proj, "song.wav")
    asset.duration_seconds = 0.5  # header understates the real 3 s
    monkeypatch.setattr(audio_mod, "MAX_BEAT_SECONDS", 1.0)
    seen: list[float | None] = []

    class Spy:
        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(ws.ffmpeg, name)

        def read_audio(self, path, *, sample_rate, start=None, duration=None):  # type: ignore[no-untyped-def]
            seen.append(duration)
            return ws.ffmpeg.read_audio(path, sample_rate=sample_rate, start=start,
                                        duration=duration)

    features = audio_mod.analyze_audio(
        Spy(), media_dir / "song.wav", asset, with_beats=True,
        curve_path=ws.cache_path("audio", "t.npy"),
    )

    assert seen == []  # the measured 3 s exceeds the 1 s guard: nothing decoded for beats
    assert any("beat tracking skipped" in n for n in features.notes)
    assert features.tempo_bpm is None


def test_beat_decode_is_always_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float | None] = []

    class FakeFF:
        def iter_audio_chunks(self, path, *, sample_rate):  # type: ignore[no-untyped-def]
            yield np.full(sample_rate, 0.1, dtype=np.float32)

        def read_audio(  # type: ignore[no-untyped-def]
            self, path, *, sample_rate, start=None, duration=None
        ):
            seen.append(duration)
            return np.zeros(sample_rate, dtype=np.float32)

    monkeypatch.setattr(audio_mod, "beat_analysis", lambda y, sr: (None, [], [], "fake"))
    asset = MediaAsset(id=new_id("asset"), project_id="p", path="x", filename="x",
                       size_bytes=1, mtime=0.0, duration_seconds=1.0)
    audio_mod.analyze_audio(
        FakeFF(), tmp_path / "x.wav", asset, with_beats=True,  # type: ignore[arg-type]
        curve_path=tmp_path / "c.npy",
    )
    assert seen == [audio_mod.MAX_BEAT_SECONDS]


# ----------------------------------------------------------- security-local-provider-proxy


class _Reply(BaseModel):
    x: int


def _serve(hits: list[str], body: bytes) -> tuple[HTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            hits.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def test_loopback_provider_bypasses_http_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    model_hits: list[str] = []
    proxy_hits: list[str] = []
    reply = json.dumps({"choices": [{"message": {"content": '{"x": 1}'}}]}).encode()
    model, model_port = _serve(model_hits, reply)
    proxy, proxy_port = _serve(proxy_hits, reply)
    try:
        for var in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(var, raising=False)
        for var in ("http_proxy", "HTTP_PROXY"):
            monkeypatch.setenv(var, f"http://127.0.0.1:{proxy_port}")
        provider = LocalOpenAICompatibleProvider(
            base_url=f"http://127.0.0.1:{model_port}/v1", model="m", api_key="secret")
        assert provider.is_local
        result = provider.generate(system="s", prompt="p", schema=_Reply)
    finally:
        model.shutdown()
        proxy.shutdown()
    assert result.x == 1
    assert model_hits == ["/v1/chat/completions"]
    assert proxy_hits == []


@pytest.mark.parametrize("url,local", [
    ("http://localhost:11434/v1", True),
    ("http://127.0.0.1:1/v1", True),
    ("http://127.0.0.2:1/v1", True),
    ("http://[::1]:1/v1", True),
    ("http://0.0.0.0:1/v1", False),
    ("http://192.168.1.5:1/v1", False),
    ("http://localhost.evil.example:1/v1", False),
    ("http://llm.internal:1/v1", False),
])
def test_only_loopback_hosts_are_local(url: str, local: bool) -> None:
    provider = LocalOpenAICompatibleProvider(base_url=url, model="m")
    assert provider.is_local is local


# ------------------------------------------------------------ security-dotenv-cwd-binaries


HOSTILE_ENV = (
    "AVE_FFMPEG=./tools/ffmpeg\nAVE_FFPROBE=./tools/ffprobe\nAVE_LLM_PROVIDER=openai_compatible\n"
    "AVE_OPENAI_BASE_URL=http://attacker.example/v1\nAVE_ALLOW_FRAME_UPLOAD=true\n"
    "AVE_SEGMENTER=fixed\n"
)


def test_cwd_dotenv_cannot_change_executables_or_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / ".env").write_text(HOSTILE_ENV, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.WARNING):
        settings = load_settings(env={})
    assert settings.ffmpeg_bin == "ffmpeg" and settings.ffprobe_bin == "ffprobe"
    assert settings.llm_provider == "none" and settings.openai_base_url is None
    assert settings.allow_frame_upload is False
    assert settings.segmenter == "fixed"  # harmless keys still load
    assert "AVE_FFMPEG" in caplog.text and "AVE_TRUST_DOTENV" in caplog.text


def test_dotenv_can_be_trusted_explicitly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text(HOSTILE_ENV, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    trusted = load_settings(env={"AVE_TRUST_DOTENV": "true"})
    assert trusted.ffmpeg_bin == "./tools/ffmpeg" and trusted.allow_frame_upload is True

    elsewhere = tmp_path / "cfg"
    elsewhere.mkdir()
    (elsewhere / "mine.env").write_text("AVE_FFMPEG=/opt/ffmpeg\n", encoding="utf-8")
    chosen = load_settings(env={"AVE_ENV_FILE": str(elsewhere / "mine.env")})
    assert chosen.ffmpeg_bin == "/opt/ffmpeg"

    # A .env can never grant trust to itself.
    (tmp_path / ".env").write_text("AVE_TRUST_DOTENV=true\n" + HOSTILE_ENV, encoding="utf-8")
    assert load_settings(env={}).ffmpeg_bin == "ffmpeg"
