"""Output-path policy (security-output-path-policy)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_video_editor.config import Settings
from ai_video_editor.errors import PathNotAllowedError
from ai_video_editor.workspace import Workspace


def test_outputs_may_not_overwrite_the_catalog_or_caches(ws) -> None:
    for target in (
        ws.settings.db_path,
        ws.settings.data_dir / "catalog.sqlite-wal",
        ws.settings.cache_dir / "frames" / "x.jpg",
        ws.settings.data_dir / "anything.mp4",
    ):
        with pytest.raises(PathNotAllowedError):
            ws.ensure_output_path(target)


def test_output_may_not_be_a_root_or_a_directory(ws) -> None:
    # `--output outputs` would derive outputs.part.mp4 / outputs.srt in the parent directory.
    with pytest.raises(PathNotAllowedError):
        ws.ensure_output_path(ws.settings.outputs_dir)
    sub = ws.settings.outputs_dir / "existing"
    sub.mkdir()
    with pytest.raises(PathNotAllowedError):
        ws.ensure_output_path(sub)


def test_normal_outputs_are_allowed(ws) -> None:
    target = ws.settings.outputs_dir / "renders" / "a.mp4"
    assert ws.ensure_output_path(target) == target.resolve()


def test_outputs_dir_containing_data_dir_still_protects_the_catalog(tmp_path: Path) -> None:
    root = tmp_path / "all"
    ws = Workspace(Settings(data_dir=root / "data", outputs_dir=root))
    try:
        with pytest.raises(PathNotAllowedError):
            ws.ensure_output_path(ws.settings.db_path)
        assert ws.ensure_output_path(root / "r.mp4") == (root / "r.mp4").resolve()
    finally:
        ws.close()
