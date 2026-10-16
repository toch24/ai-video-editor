"""Workspace: settings + catalog + ffmpeg + path policy, shared by every command."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ai_video_editor.config import Settings, load_settings
from ai_video_editor.domain.models import MediaAsset, Project
from ai_video_editor.errors import NotFoundError, PathNotAllowedError
from ai_video_editor.media.ffmpeg import FFmpeg
from ai_video_editor.storage.repository import Repository


def normalize_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def is_within(path: Path, roots: Iterable[Path]) -> bool:
    resolved = normalize_path(path)
    for root in roots:
        try:
            resolved.relative_to(normalize_path(root))
            return True
        except ValueError:
            continue
    return False


def ensure_within(path: str | Path, roots: Iterable[str | Path], what: str = "path") -> Path:
    resolved = normalize_path(path)
    root_paths = [normalize_path(r) for r in roots]
    if not is_within(resolved, root_paths):
        allowed = ", ".join(str(r) for r in root_paths) or "(none configured)"
        raise PathNotAllowedError(f"{what} {resolved} is outside the allowed roots: {allowed}")
    return resolved


class Workspace:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self.settings.ensure_dirs()
        self.repo = Repository(self.settings.db_path)
        self.ffmpeg = FFmpeg(self.settings.ffmpeg_bin, self.settings.ffprobe_bin)

    def close(self) -> None:
        self.repo.close()

    # ------------------------------------------------------------------ paths

    def cache_path(self, kind: str, *parts: str) -> Path:
        path = self.settings.cache_dir / kind
        for part in parts:
            path = path / part
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def output_path(self, *parts: str) -> Path:
        path = self.settings.outputs_dir
        for part in parts:
            path = path / part
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def allowed_media_roots(self, project: Project) -> list[Path]:
        return [normalize_path(r) for r in project.media_roots]

    def ensure_media_path(self, project: Project, path: str | Path) -> Path:
        return ensure_within(path, project.media_roots, what="media path")

    def ensure_output_path(self, path: str | Path) -> Path:
        return ensure_within(
            path, [self.settings.outputs_dir, self.settings.data_dir], what="output path"
        )

    # ------------------------------------------------------------------ lookups

    def project(self, ref: str) -> Project:
        found = self.repo.find(Project, ref)
        if found:
            return found
        matches = self.repo.list(Project, name=ref)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise NotFoundError(f"project name '{ref}' is ambiguous; use its id")
        raise NotFoundError(f"project '{ref}' not found")

    def assets(self, project_id: str, *, usable_only: bool = False) -> list[MediaAsset]:
        assets = self.repo.list(MediaAsset, project_id=project_id)
        return [a for a in assets if a.usable] if usable_only else assets

    def asset_file(self, asset: MediaAsset) -> Path:
        """Return the asset's path after re-checking it is inside its project's roots."""
        project = self.repo.get(Project, asset.project_id)
        return self.ensure_media_path(project, asset.path)
