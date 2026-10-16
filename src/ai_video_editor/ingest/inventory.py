"""Stage A: media inventory.

Walks a folder, probes every media file with ffprobe, hashes it, detects duplicates and
persists ``MediaAsset`` records. Re-running is idempotent: unchanged files (same size
and mtime) are not re-probed or re-hashed. Source media is never copied or transcoded.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ai_video_editor.domain.common import StageResult, StageStatus, new_id, utcnow
from ai_video_editor.domain.models import (
    AssetStatus,
    AudioFeatures,
    MediaAsset,
    MediaRole,
    Project,
    Shot,
    Transcript,
)
from ai_video_editor.errors import MediaError, ToolMissingError
from ai_video_editor.media.ffmpeg import FFmpeg, parse_rate
from ai_video_editor.workspace import Workspace, is_within, normalize_path

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts", ".m2ts", ".mxf", ".webm", ".mpg",
    ".mpeg", ".3gp", ".wmv", ".dv", ".insv", ".lrv",
}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aif", ".aiff"}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

HASH_METHOD = "sha256-sampled-v1"
_CHUNK = 4 * 1024 * 1024


def content_hash(path: Path) -> str:
    """SHA-256 over the size and three 4 MiB samples (whole file when small).

    Hashing every byte of multi-gigabyte camera files is slow; size plus head/middle/tail
    samples identifies copies reliably in practice. The method name is stored so a full
    hash can be introduced later without ambiguity.
    """
    size = path.stat().st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode())
    with path.open("rb") as fh:
        if size <= 3 * _CHUNK:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        else:
            for offset in (0, size // 2 - _CHUNK // 2, size - _CHUNK):
                fh.seek(offset)
                digest.update(fh.read(_CHUNK))
    return digest.hexdigest()


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    for candidate in (text, text.split(".")[0]):
        try:
            return datetime.fromisoformat(candidate)
        except ValueError:
            continue
    return None


def apply_probe(asset: MediaAsset, data: dict[str, Any]) -> None:
    """Fill technical metadata on ``asset`` from ffprobe JSON."""
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    video = next(
        (
            s for s in streams
            if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic")  # cover art is not video
        ),
        None,
    )
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    durations = [fmt.get("duration")] + [s.get("duration") for s in (video, audio) if s]
    duration = next((float(d) for d in durations if d not in (None, "N/A")), None)
    asset.duration_seconds = duration
    asset.has_video = video is not None
    asset.has_audio = audio is not None
    if video:
        asset.width = video.get("width")
        asset.height = video.get("height")
        asset.fps = parse_rate(video.get("avg_frame_rate")) or parse_rate(
            video.get("r_frame_rate")
        )
        asset.video_codec = video.get("codec_name")
        rotation = 0
        for side in video.get("side_data_list", []) or []:
            if "rotation" in side:
                rotation = int(float(side["rotation"]))
        if not rotation and video.get("tags", {}).get("rotate"):
            rotation = int(float(video["tags"]["rotate"]))
        asset.rotation = rotation
    if audio:
        asset.audio_codec = audio.get("codec_name")
        asset.audio_channels = audio.get("channels")
        rate = audio.get("sample_rate")
        asset.audio_sample_rate = int(rate) if rate else None

    tags: dict[str, str] = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    for stream in streams:
        for key, value in (stream.get("tags") or {}).items():
            tags.setdefault(key.lower(), value)
    asset.creation_time = _parse_time(
        tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
    )
    asset.start_timecode = tags.get("timecode")


@dataclass
class IngestReport:
    folder: str
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{len(self.added)} added, {len(self.updated)} updated, "
            f"{len(self.unchanged)} unchanged, {len(self.unreadable)} unreadable, "
            f"{len(self.duplicates)} duplicates, {len(self.missing)} missing, "
            f"{len(self.skipped)} non-media files skipped"
        )


def default_role(path: Path) -> MediaRole:
    return MediaRole.MUSIC if path.suffix.lower() in AUDIO_EXTENSIONS else MediaRole.FOOTAGE


def iter_media_files(folder: Path, recursive: bool) -> tuple[list[Path], list[Path]]:
    media: list[Path] = []
    other: list[Path] = []
    walker = folder.rglob("*") if recursive else folder.glob("*")
    for path in sorted(walker):
        if not path.is_file() or path.name.startswith("."):
            continue
        (media if path.suffix.lower() in MEDIA_EXTENSIONS else other).append(path)
    return media, other


def drop_derived(ws: Workspace, asset_id: str) -> None:
    """Delete everything analysis derived from an asset's old content (rows and caches)."""
    for model in (Shot, Transcript, AudioFeatures):
        ws.repo.delete_where(model, media_asset_id=asset_id)
    cache = ws.settings.cache_dir
    shutil.rmtree(cache / "frames" / asset_id, ignore_errors=True)
    for kind, name in (("visual", f"{asset_id}.npz"), ("embeddings", f"{asset_id}.npy"),
                       ("audio", f"{asset_id}.npy")):
        (cache / kind / name).unlink(missing_ok=True)


def ingest_path(
    ws: Workspace,
    project: Project,
    target: Path,
    *,
    role: MediaRole | None = None,
    recursive: bool = True,
) -> IngestReport:
    """Ingest a folder (or a single file) into ``project``.

    The folder is added to the project's media roots if not already covered: ingesting a
    folder is the user's explicit permission for the project to read it.
    """
    ff: FFmpeg = ws.ffmpeg
    ff.require()
    target = normalize_path(target)
    if not target.exists():
        raise MediaError(f"{target} does not exist")
    folder = target if target.is_dir() else target.parent
    report = IngestReport(folder=str(target))

    roots = [Path(r) for r in project.media_roots]
    if not is_within(folder, roots):
        project.media_roots = [*project.media_roots, str(folder)]
        project.updated_at = utcnow()
        ws.repo.save(project)
        report.warnings.append(f"added media root {folder}")
        roots = [Path(r) for r in project.media_roots]

    if target.is_dir():
        files, others = iter_media_files(target, recursive)
        report.skipped = [str(p) for p in others]
    else:
        files = [target] if target.suffix.lower() in MEDIA_EXTENSIONS else []
        if not files:
            report.skipped.append(str(target))

    existing = {a.path: a for a in ws.repo.list(MediaAsset, project_id=project.id)}
    touched: list[MediaAsset] = []
    reset_ids: list[str] = []
    for path in files:
        key = str(path)
        stat = path.stat()
        asset = existing.get(key)
        # A link listed under the root can point anywhere; analysis refuses such files, so
        # catalogue them as unreadable instead of reading (probing, hashing) them.
        confined = is_within(path, roots)
        if (
            confined
            and asset is not None
            and asset.size_bytes == stat.st_size
            and asset.mtime == stat.st_mtime
            and asset.stage_complete("probe")
            # A file that came back (or was repaired) must be re-evaluated, not left flagged.
            and asset.status not in (AssetStatus.MISSING, AssetStatus.UNREADABLE)
            and (role is None or asset.role == role)
        ):
            report.unchanged.append(key)
            touched.append(asset)
            continue
        is_new = asset is None
        if asset is None:
            asset = MediaAsset(
                id=new_id("asset"),
                project_id=project.id,
                role=role or default_role(path),
                path=key,
                filename=path.name,
                size_bytes=stat.st_size,
                mtime=stat.st_mtime,
            )
        else:
            changed = (
                asset.size_bytes != stat.st_size or asset.mtime != stat.st_mtime
                or (role is not None and asset.role != role)
            )
            if changed:
                # The file changed: earlier analysis (and its rows) no longer describe it.
                # A file that merely came back unchanged keeps its analysis.
                asset.analysis = {}
                reset_ids.append(asset.id)
            asset.size_bytes = stat.st_size
            asset.mtime = stat.st_mtime
            if role is not None:
                asset.role = role
        asset.status = AssetStatus.OK
        asset.error_details = None
        asset.duplicate_of = None
        try:
            if not confined:
                raise MediaError(
                    f"symlink points outside the media roots: {normalize_path(path)}"
                )
            apply_probe(asset, ff.probe(path))
            if not asset.has_video and not asset.has_audio:
                raise MediaError("no audio or video streams")
            if asset.duration_seconds is None or asset.duration_seconds <= 0:
                raise MediaError("could not determine a positive duration")
            asset.content_hash = content_hash(path)
            asset.hash_method = HASH_METHOD
            asset.analysis["probe"] = StageResult(status=StageStatus.COMPLETE, method="ffprobe")
        except ToolMissingError:
            raise
        except (MediaError, OSError, ValueError) as exc:
            asset.status = AssetStatus.UNREADABLE
            asset.error_details = str(exc)
            asset.analysis["probe"] = StageResult(
                status=StageStatus.FAILED, method="ffprobe", error=str(exc)
            )
            report.unreadable.append(key)
        asset.updated_at = utcnow()
        touched.append(asset)
        if asset.status != AssetStatus.UNREADABLE:
            (report.added if is_new else report.updated).append(key)

    # Files previously catalogued under this target that have disappeared.
    seen = {a.path for a in touched}
    for path_str, asset in existing.items():
        if path_str in seen:
            continue
        path = Path(path_str)
        under_target = path == target or (target.is_dir() and is_within(path, [target]))
        if under_target and not path.exists():
            asset.status = AssetStatus.MISSING
            asset.error_details = "file no longer exists"
            asset.updated_at = utcnow()
            touched.append(asset)
            report.missing.append(path_str)

    with ws.repo.transaction():
        for asset_id in reset_ids:
            drop_derived(ws, asset_id)
        ws.repo.save_many(touched)
        report.duplicates = mark_duplicates(ws, project.id)
    return report


def mark_duplicates(ws: Workspace, project_id: str) -> list[str]:
    """Mark byte-identical copies within a project; the first path (sorted) is canonical."""
    assets = ws.repo.list(MediaAsset, project_id=project_id)
    by_hash: dict[str, list[MediaAsset]] = {}
    for asset in assets:
        if asset.status in (AssetStatus.UNREADABLE, AssetStatus.MISSING) or not asset.content_hash:
            continue
        by_hash.setdefault(asset.content_hash, []).append(asset)
    duplicates: list[str] = []
    changed: list[MediaAsset] = []
    for group in by_hash.values():
        group.sort(key=lambda a: a.path)
        canonical = group[0]
        if canonical.status == AssetStatus.DUPLICATE:
            canonical.status, canonical.duplicate_of = AssetStatus.OK, None
            changed.append(canonical)
        for dup in group[1:]:
            if dup.status != AssetStatus.DUPLICATE or dup.duplicate_of != canonical.id:
                dup.status = AssetStatus.DUPLICATE
                dup.duplicate_of = canonical.id
                changed.append(dup)
            duplicates.append(dup.path)
    ws.repo.save_many(changed)
    return duplicates

