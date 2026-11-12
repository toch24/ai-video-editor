from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ai_video_editor.config import Settings
from ai_video_editor.workspace import Workspace

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        outputs_dir=tmp_path / "outputs",
        transcriber="sidecar",
        visual_sample_fps=4.0,
        frame_width=160,
    )


@pytest.fixture
def ws(settings: Settings):
    workspace = Workspace(settings)
    yield workspace
    workspace.close()


@pytest.fixture
def media_dir(tmp_path: Path) -> Path:
    path = tmp_path / "media"
    path.mkdir()
    return path
