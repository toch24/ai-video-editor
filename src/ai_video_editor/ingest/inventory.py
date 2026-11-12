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
from ai_video_editor.media.timebase import standard_rate
from ai_video_editor.workspace import Workspace, is_within, normalize_path

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts", ".m2ts", ".mxf", ".webm", ".mpg",
    ".mpeg", ".3gp", ".wmv", ".dv", ".insv", ".lrv",
}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aif", ".aiff"}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

HASH_METHOD = "sha256-sampled-v1"
# Version of the facts apply_probe records; an older record is re-probed on ingest.
PROBE_VERSION = 2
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


INTERLACED_FIELD_ORDERS = {"tt", "bb", "tb", "bt"}
# A frame rate within this relative distance of a standard rate is that rate (phones
# report e.g. 29.87 average for nominal 29.97/30 footage).
_NEAR_STANDARD = 0.02


def choose_frame_rate(avg: float | None, nominal: float | None) -> tuple[float | None, bool]:
    """The frame grid to edit ``avg``/``nominal`` (ffprobe avg/r_frame_rate) footage on.

    Returns ``(fps, variable)``. Constant-rate files report the same value twice. For
    variable-frame-rate files (phones, screen recordings, edited trailers) the average is
    an arbitrary number like 16.44 that no timeline can use; the nominal rate is used when
    it is a standard rate, otherwise the standard rate nearest the average. Timebase-like
    nominal rates (90000, 1000 fps in Matroska) are never used.
    """
    if avg is None and nominal is None:
        return None, False
    if avg is None or nominal is None:
        return avg or nominal, False
    variable = abs(avg - nominal) / max(nominal, 1e-9) > 0.001
    if not variable:
        return avg, False
    for candidate in (
        standard_rate(avg),
        standard_rate(nominal) if nominal <= 240 else None,  # not a 90 kHz/1 kHz timebase
        standard_rate(avg, tolerance=avg * _NEAR_STANDARD),
    ):
        if candidate is not None:
            return float(candidate), True
    return (nominal if nominal <= 240 else avg), True


def _sar(value: str | None) -> tuple[int, int] | None:
    if not value or value in ("N/A", "0:1", "1:1"):
        return None
    num, _, den = value.partition(":")
    try:
        n, d = int(num), int(den)
    except ValueError:
        return None
    return (n, d) if n > 0 and d > 0 else None


def _start(stream: dict[str, Any] | None) -> float | None:
    value = (stream or {}).get("start_time")
    try:
        return float(value) if value not in (None, "N/A") else None
    except (TypeError, ValueError):
        return None


def apply_probe(asset: MediaAsset, data: dict[str, Any]) -> dict[str, Any]:
    """Fill technical metadata on ``asset`` from ffprobe JSON.

    Returns probe facts the asset model has no field for (pixel aspect, display size,
    interlacing, variable frame rate, stream start offsets, extra audio streams); ingest
    stores them as the ``probe`` stage detail.
    """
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
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    audio = audios[0] if audios else None
    facts: dict[str, Any] = {"probe_version": PROBE_VERSION}

    durations = [fmt.get("duration")] + [s.get("duration") for s in (video, audio) if s]
    duration = next((float(d) for d in durations if d not in (None, "N/A")), None)
    asset.duration_seconds = duration
    asset.has_video = video is not None
    asset.has_audio = audio is not None
    if video:
        asset.width = video.get("width")
        asset.height = video.get("height")
        avg = parse_rate(video.get("avg_frame_rate"))
        nominal = parse_rate(video.get("r_frame_rate"))
        asset.fps, variable = choose_frame_rate(avg, nominal)
        facts["frame_rate_mode"] = "vfr" if variable else "cfr"
        if variable:
            facts["avg_frame_rate"] = avg
            facts["r_frame_rate"] = nominal
        asset.video_codec = video.get("codec_name")
        rotation = 0
        for side in video.get("side_data_list", []) or []:
            if "rotation" in side:
                rotation = int(float(side["rotation"]))
        if not rotation and video.get("tags", {}).get("rotate"):
            rotation = int(float(video["tags"]["rotate"]))
        asset.rotation = rotation
        sar = _sar(video.get("sample_aspect_ratio"))
        if sar and asset.width and asset.height:
            facts["sample_aspect_ratio"] = f"{sar[0]}:{sar[1]}"
            facts["display_width"] = int(round(asset.width * sar[0] / sar[1] / 2)) * 2
            facts["display_height"] = int(asset.height)
        field_order = video.get("field_order")
        if field_order and field_order not in ("unknown", "progressive"):
            facts["field_order"] = field_order
            facts["interlaced"] = field_order in INTERLACED_FIELD_ORDERS
        if _start(video) is not None:
            facts["video_start"] = _start(video)
    if audio:
        asset.audio_codec = audio.get("codec_name")
        asset.audio_channels = audio.get("channels")
        rate = audio.get("sample_rate")
        asset.audio_sample_rate = int(rate) if rate else None
        if _start(audio) is not None:
            facts["audio_start"] = _start(audio)
        if len(audios) > 1:
            # Analysis and rendering use the first audio stream only.
            facts["audio_streams"] = len(audios)

    tags: dict[str, str] = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    for stream in streams:
        for key, value in (stream.get("tags") or {}).items():
            tags.setdefault(key.lower(), value)
    asset.creation_time = _parse_time(
        tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
    )
    asset.start_timecode = tags.get("timecode")
    return facts


def display_dimensions(asset: MediaAsset) -> tuple[int, int] | None:
    """Displayed picture size: pixel aspect ratio (from the probe facts) and rotation applied.

    ``MediaAsset.display_size`` only applies rotation; anamorphic footage (DV, PAL/NTSC
    SD, some broadcast and drone files) would otherwise be treated as squeezed.
    """
    probe = asset.analysis.get("probe")
    detail = probe.detail if probe is not None else {}
    width, height = detail.get("display_width"), detail.get("display_height")
    if not (isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0):
        return asset.display_size
    if abs(asset.rotation) % 180 == 90:
        return height, width
    return width, height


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
            # Records from before the current probe facts are re-probed (analysis kept).
            and asset.analysis["probe"].detail.get("probe_version") == PROBE_VERSION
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
            facts = apply_probe(asset, ff.probe(path))
            if not asset.has_video and not asset.has_audio:
                raise MediaError("no audio or video streams")
            if asset.duration_seconds is None or asset.duration_seconds <= 0:
                raise MediaError("could not determine a positive duration")
            asset.content_hash = content_hash(path)
            asset.hash_method = HASH_METHOD
            asset.analysis["probe"] = StageResult(
                status=StageStatus.COMPLETE, method="ffprobe", detail=facts
            )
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
