"""Render regressions: frame-grid placement, bounded chunks, cache keys, odd paths, limits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ai_video_editor.config import Settings
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import MediaAsset, Project, Transcript, TranscriptSegment
from ai_video_editor.domain.plan import (
    CaptionSettings,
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
from ai_video_editor.media.ffmpeg import FFmpeg
from ai_video_editor.rendering import ffmpeg_renderer
from ai_video_editor.rendering.ffmpeg_renderer import CHUNK_SIZE, Renderer
from ai_video_editor.workspace import Workspace
from tests.conftest import requires_ffmpeg
from tests.media_factory import make_video

pytestmark = [requires_ffmpeg, pytest.mark.slow]

FPS = 25.0
RGB = {"red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 128, 0), "yellow": (255, 255, 0)}
# Characters that are special to the filtergraph parser, the option parser or the
# concat demuxer, plus spaces.
NASTY = "Tom's [cut], a:b; c d"


def _workspace(root: Path) -> Workspace:
    return Workspace(Settings(data_dir=root / "data", outputs_dir=root / "outputs",
                              transcriber="sidecar", visual_sample_fps=4.0, frame_width=160))


def _assets(ws: Workspace, media_dir: Path, colors: list[str], *, seconds: float = 6.0
            ) -> tuple[Project, dict[str, MediaAsset]]:
    media_dir.mkdir(parents=True, exist_ok=True)
    for color in colors:
        make_video(media_dir / f"{color}.mp4", [(color, seconds)], size=(64, 48))
    proj = Project(id=new_id("proj"), name="r", media_roots=[str(media_dir.resolve())])
    ws.repo.save(proj)
    ingest_path(ws, proj, media_dir)
    assets = {Path(a.path).stem: a for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    return proj, assets


def _plan(proj: Project, clips: list[PlanClip], **extra: Any) -> EditPlan:
    plan = EditPlan(id=new_id("plan"), project_id=proj.id,
                    planner=PlannerInfo(name="test", version="1"), driver=EditDriver.VISUAL,
                    ordering=Ordering.FREE, target_duration_seconds=1.0,
                    output=OutputSettings(width=64, height=48, fps=FPS), clips=clips, **extra)
    plan.target_duration_seconds = plan.program_duration
    return plan


def _v1(assets: dict[str, MediaAsset], spec: list[tuple[str, float, str, float]]
        ) -> list[PlanClip]:
    """(color, timeline length, transition into it, transition length) -> gapless V1."""
    clips: list[PlanClip] = []
    end = 0.0
    for k, (color, length, trans, d) in enumerate(spec):
        start = end - d if trans == "crossfade" else end
        clips.append(PlanClip(id=f"c{k}", media_asset_id=assets[color].id,
                              source_start_seconds=0.5, source_end_seconds=0.5 + length,
                              timeline_start_seconds=start,
                              transition_in=PlanTransition(type=trans, duration_seconds=d)))
        end = start + length
    return clips


def _rgb(ws: Workspace, path: Path, t: float) -> np.ndarray:
    frames = ws.ffmpeg.iter_rgb_frames(path, fps=FPS, width=8, height=6, start=t, duration=0.1)
    frame = next(frames)
    frames.close()
    return frame.reshape(-1, 3).mean(axis=0)


def _is(ws: Workspace, path: Path, t: float, color: str) -> bool:
    return bool(np.abs(_rgb(ws, path, t) - np.array(RGB[color])).max() < 60)


def _duration(ws: Workspace, path: Path) -> float:
    return float(ws.ffmpeg.probe(path)["format"]["duration"])


class _Spy:
    """Wrap FFmpeg.run and remember the largest number of inputs one process opened."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.calls = 0
        self.max_inputs = 0
        real = FFmpeg.run

        def run(ff: FFmpeg, args: list[str], **kw: Any) -> Any:
            self.calls += 1
            self.max_inputs = max(self.max_inputs, list(args).count("-i"))
            return real(ff, args, **kw)

        monkeypatch.setattr(FFmpeg, "run", run)


def test_crossfades_do_not_drift_v1_off_the_plan_grid(ws, media_dir: Path) -> None:
    """0.5 s crossfades at 25 fps are 12.5 frames; positions must stay on the plan grid."""
    proj, assets = _assets(ws, media_dir, ["red", "blue", "green"])
    spec = [("red" if k % 2 == 0 else "blue", 2.0, "crossfade" if k else "cut", 0.5 if k else 0)
            for k in range(15)]
    spec.append(("green", 2.0, "cut", 0.0))
    plan = _plan(proj, _v1(assets, spec))
    cut = plan.clips[-1].timeline_start_seconds
    assert cut == pytest.approx(23.0)
    out = Renderer(ws).render(plan, quality="draft").output
    assert _duration(ws, out) == pytest.approx(25.0, abs=0.08)
    # The final cut lands where the plan puts it, not 7 frames later.
    assert not _is(ws, out, cut - 0.1, "green")
    assert _is(ws, out, cut + 0.06, "green"), _rgb(ws, out, cut + 0.06)
    assert _is(ws, out, 24.9, "green")


def test_long_crossfade_chain_is_split_into_bounded_chunks(ws, media_dir: Path,
                                                           monkeypatch: pytest.MonkeyPatch
                                                           ) -> None:
    proj, assets = _assets(ws, media_dir, ["red", "blue", "green"])
    n = 2 * CHUNK_SIZE + 1
    spec = [("red" if k % 2 == 0 else "blue", 1.5, "crossfade" if k else "cut", 0.5 if k else 0)
            for k in range(n)]
    spec.append(("green", 1.0, "cut", 0.0))
    plan = _plan(proj, _v1(assets, spec))
    spy = _Spy(monkeypatch)
    out = Renderer(ws).render(plan, quality="draft").output
    # No ffmpeg process opens (much) more than one chunk's worth of clips.
    assert spy.max_inputs <= CHUNK_SIZE + 1, spy.max_inputs
    assert _duration(ws, out) == pytest.approx(plan.program_duration, abs=0.08)
    for clip in plan.track_clips(Track.V1):
        mid = clip.timeline_start_seconds + clip.timeline_duration / 2
        color = next(k for k, a in assets.items() if a.id == clip.media_asset_id)
        assert _is(ws, out, mid - 0.05, color), (clip.id, mid, _rgb(ws, out, mid - 0.05))
    cut = plan.clips[-1].timeline_start_seconds
    assert not _is(ws, out, cut - 0.1, "green")
    assert _is(ws, out, cut + 0.06, "green")


def test_chunk_boundaries_on_every_transition_type(ws, media_dir: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Small chunks so that boundaries fall on a crossfade, a dip and a cut."""
    monkeypatch.setattr(ffmpeg_renderer, "CHUNK_SIZE", 2)
    proj, assets = _assets(ws, media_dir, ["red", "blue", "green", "yellow"])
    spec = [("red", 2.0, "cut", 0.0), ("blue", 2.0, "crossfade", 0.5),
            ("green", 2.0, "dip_to_black", 0.4), ("yellow", 2.0, "crossfade", 0.5),
            ("red", 2.0, "cut", 0.0), ("blue", 2.0, "crossfade", 0.5),
            ("green", 2.0, "dip_to_black", 0.6)]
    plan = _plan(proj, _v1(assets, spec))
    spy = _Spy(monkeypatch)
    out = Renderer(ws).render(plan, quality="draft").output
    assert spy.max_inputs <= 3
    assert _duration(ws, out) == pytest.approx(plan.program_duration, abs=0.08)
    clips = plan.track_clips(Track.V1)
    for clip in clips:
        mid = clip.timeline_start_seconds + clip.timeline_duration / 2
        color = next(k for k, a in assets.items() if a.id == clip.media_asset_id)
        assert _is(ws, out, mid - 0.05, color), (clip.id, _rgb(ws, out, mid - 0.05))
    for clip in clips:
        if clip.transition_in.type == "dip_to_black":
            assert _rgb(ws, out, clip.timeline_start_seconds - 0.02).max() < 60
        elif clip.transition_in.type == "crossfade":  # halfway: a mix of both colours
            t = clip.timeline_start_seconds + 0.25 - 0.02
            assert not any(_is(ws, out, t, c) for c in RGB), (clip.id, _rgb(ws, out, t))


def test_overlay_cache_entry_is_not_reused_for_a_muted_v1_clip(ws, media_dir: Path) -> None:
    proj, assets = _assets(ws, media_dir, ["red", "blue"])
    base = _v1(assets, [("red", 4.0, "cut", 0.0)])
    overlay = PlanClip(id="o1", track=Track.V2, media_asset_id=assets["blue"].id,
                       source_start_seconds=1.0, source_end_seconds=3.0,
                       timeline_start_seconds=1.0, use_source_audio=False)
    Renderer(ws).render(_plan(proj, [*base, overlay]), quality="draft")
    muted = PlanClip(id="m", media_asset_id=assets["blue"].id, source_start_seconds=1.0,
                     source_end_seconds=3.0, timeline_start_seconds=0.0, use_source_audio=False)
    out = Renderer(ws).render(_plan(proj, [muted]), quality="draft").output
    streams = {s["codec_type"] for s in ws.ffmpeg.probe(out)["streams"]}
    assert streams == {"video", "audio"}


def test_concat_list_survives_special_characters_in_the_data_dir(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg_renderer, "CHUNK_SIZE", 1)  # forces the concat list
    ws = _workspace(tmp_path / NASTY)
    try:
        proj, assets = _assets(ws, tmp_path / NASTY / "media", ["red", "blue"])
        plan = _plan(proj, _v1(assets, [("red", 2.0, "cut", 0.0), ("blue", 2.0, "cut", 0.0)]))
        out = Renderer(ws).render(plan, quality="draft").output
        assert _duration(ws, out) == pytest.approx(4.0, abs=0.08)
        assert _is(ws, out, 1.0, "red") and _is(ws, out, 3.0, "blue")
    finally:
        ws.close()


@pytest.mark.parametrize("name", [NASTY, "plain", "back\\slash's %d =x"])
def test_burned_captions_survive_special_characters_in_paths(tmp_path: Path, name: str) -> None:
    ws = _workspace(tmp_path / name)
    try:
        proj, assets = _assets(ws, tmp_path / name / "media", ["red", "blue"])
        ws.repo.save(Transcript(id=new_id("tr"), media_asset_id=assets["red"].id,
                                provider="test", segments=[TranscriptSegment(
                                    start=0.6, end=1.8, text="Hello there, friends.")]))
        clips = _v1(assets, [("red", 2.0, "cut", 0.0), ("blue", 2.0, "cut", 0.0)])
        plan = _plan(proj, clips, captions=CaptionSettings(enabled=True, burn_in=True))
        target = ws.settings.outputs_dir / f"{name} x.mp4"
        result = Renderer(ws).render(plan, quality="draft", output=target)
        assert result.output.exists() and result.output.name == f"{name} x.mp4"
        assert result.srt is not None and "Hello there" in result.srt.read_text()
        assert _duration(ws, result.output) == pytest.approx(4.0, abs=0.08)
        assert _is(ws, result.output, 3.0, "blue")
    finally:
        ws.close()


@pytest.mark.parametrize("change", [
    {"loudness_target_lufs": 0.0},
    {"loudness_target_lufs": -100.0},
    {"width": 100_000},
    {"fps": 1000.0},
])
def test_out_of_range_output_values_are_refused_before_encoding(
        ws, media_dir: Path, change: dict[str, float], monkeypatch: pytest.MonkeyPatch) -> None:
    proj, assets = _assets(ws, media_dir, ["red"])
    plan = _plan(proj, _v1(assets, [("red", 2.0, "cut", 0.0)]))
    plan.output = plan.output.model_copy(update=change)
    spy = _Spy(monkeypatch)
    with pytest.raises(PlanValidationError):
        Renderer(ws).render(plan, quality="final")
    assert spy.calls == 0


@pytest.mark.parametrize("field,value", [("gain_db", float("nan")), ("gain_db", 400.0),
                                         ("music_duck_db", float("inf"))])
def test_non_finite_or_absurd_gains_are_refused(ws, media_dir: Path, field: str, value: float,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    proj, assets = _assets(ws, media_dir, ["red"])
    plan = _plan(proj, _v1(assets, [("red", 2.0, "cut", 0.0)]))
    # The schema refuses NaN/inf on assignment; model_copy skips validation so the
    # renderer's own guard (plans loaded via model_construct etc.) is still exercised.
    if field == "gain_db":
        plan.clips[0] = plan.clips[0].model_copy(update={"gain_db": value})
    else:
        plan = plan.model_copy(update={"music_duck_db": value})
    spy = _Spy(monkeypatch)
    with pytest.raises(PlanValidationError):
        Renderer(ws).render(plan, quality="draft")
    assert spy.calls == 0


def test_non_finite_gains_are_refused_by_the_schema(ws, media_dir: Path) -> None:
    from pydantic import ValidationError

    proj, assets = _assets(ws, media_dir, ["red"])
    plan = _plan(proj, _v1(assets, [("red", 2.0, "cut", 0.0)]))
    with pytest.raises(ValidationError):
        plan.clips[0].gain_db = float("nan")
    with pytest.raises(ValidationError):
        plan.music_duck_db = float("inf")
