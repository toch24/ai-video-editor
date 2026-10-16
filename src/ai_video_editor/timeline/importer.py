"""Reference timeline import: relink clips to catalogued media and persist edit decisions.

Mapping is explicit about uncertainty. Every decision records how its media was found
(exact path, file name, clip name, stem) and a confidence. Clips that cannot be mapped
are kept with ``media_asset_id=None`` and reported, never silently dropped.
"""

from __future__ import annotations

import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ai_video_editor.domain.common import Provenance, new_id
from ai_video_editor.domain.models import (
    AssetStatus,
    EditDecision,
    EditExample,
    ImportStatus,
    MediaAsset,
    MediaRole,
    Project,
    ReferenceTimeline,
    Shot,
    TrackKind,
)
from ai_video_editor.errors import TimelineImportError
from ai_video_editor.timeline.adapters import (
    RawClip,
    RawTimeline,
    basename_of,
    read_timeline,
    url_to_path,
)
from ai_video_editor.workspace import Workspace, normalize_path

MIN_CONFIDENCE = 0.5  # below this a mapped clip is reported as unreliable
_TC = re.compile(r"^(\d{1,2})[:;.](\d{2})[:;.](\d{2})([:;.])(\d{2,3})$")


def parse_timecode(tc: str | None, fps: float | None) -> float | None:
    """SMPTE timecode to seconds. Drop-frame (';') is handled for 29.97/59.94."""
    if not tc or not fps:
        return None
    m = _TC.match(tc.strip())
    if not m:
        return None
    hh, mm, ss, sep, ff = int(m[1]), int(m[2]), int(m[3]), m[4], int(m[5])
    nominal = round(fps)
    frames = ((hh * 60 + mm) * 60 + ss) * nominal + ff
    if sep == ";" and nominal in (30, 60):
        drop = 2 if nominal == 30 else 4
        total_minutes = hh * 60 + mm
        frames -= drop * (total_minutes - total_minutes // 10)
    return frames / fps


@dataclass
class Mapping:
    asset: MediaAsset | None
    confidence: float
    method: str
    source_start: float  # seconds into the file
    notes: list[str] = field(default_factory=list)


class MediaIndex:
    def __init__(self, assets: list[MediaAsset]):
        canonical = {a.id: a for a in assets}
        self.assets = [a for a in assets if a.status in (AssetStatus.OK, AssetStatus.DUPLICATE)]
        self._canonical = canonical
        self.by_path: dict[str, MediaAsset] = {}
        self.by_name: dict[str, list[MediaAsset]] = {}
        self.by_stem: dict[str, list[MediaAsset]] = {}
        for asset in self.assets:
            self.by_path[str(normalize_path(asset.path))] = asset
            self.by_name.setdefault(asset.filename.lower(), []).append(asset)
            self.by_stem.setdefault(Path(asset.filename).stem.lower(), []).append(asset)

    def _canon(self, asset: MediaAsset) -> MediaAsset:
        if asset.status == AssetStatus.DUPLICATE and asset.duplicate_of in self._canonical:
            return self._canonical[asset.duplicate_of]
        return asset

    @staticmethod
    def _file_offset(asset: MediaAsset, raw: RawClip) -> tuple[float, list[str], bool]:
        notes: list[str] = []
        if raw.available_start is not None:
            start = raw.source_start - raw.available_start
        else:
            start = raw.source_start
        duration = asset.duration_seconds or 0.0
        used_tc = False
        if start + raw.source_duration > duration + 0.25 and asset.start_timecode:
            tc = parse_timecode(asset.start_timecode, asset.fps)
            if tc is not None and start - tc >= 0:
                start -= tc
                used_tc = True
                notes.append(f"source time converted using start timecode {asset.start_timecode}")
        return start, notes, used_tc

    def _fits(self, asset: MediaAsset, raw: RawClip) -> bool:
        start, _, _ = self._file_offset(asset, raw)
        tol = max(0.1, 2.0 / (asset.fps or 25.0))
        return start >= -tol and start + raw.source_duration <= (asset.duration_seconds or 0) + tol

    def _pick(self, group: list[MediaAsset], raw: RawClip) -> tuple[MediaAsset | None, bool]:
        group = list({self._canon(a).id: self._canon(a) for a in group}.values())
        if len(group) == 1:
            return group[0], False
        fitting = [a for a in group if self._fits(a, raw)]
        if len(fitting) == 1:
            return fitting[0], False
        return (fitting or group)[0] if group else None, bool(group)

    def resolve(self, raw: RawClip, *, prefer_name: bool) -> Mapping:
        if raw.generator_kind:
            return Mapping(None, 0.0, f"generator:{raw.generator_kind}", 0.0)
        path = url_to_path(raw.target_url)
        url_base = (basename_of(path) or "").lower()
        name = (raw.name or "").strip().lower()

        found: list[tuple[MediaAsset, float, str]] = []
        if path and str(normalize_path(path)) in self.by_path:
            found.append((self._canon(self.by_path[str(normalize_path(path))]), 1.0, "path"))
        lookups = [("name", name), ("url_filename", url_base)]
        if not prefer_name:
            lookups.reverse()
        for method, key in lookups:
            if key and key in self.by_name:
                asset, ambiguous = self._pick(self.by_name[key], raw)
                if asset:
                    conf = 0.9 if method == "url_filename" else 0.8
                    found.append((asset, conf * (0.8 if ambiguous else 1.0), method))
        for method, key in (("url_stem", Path(url_base).stem), ("name_stem", Path(name).stem)):
            if key and key in self.by_stem:
                asset, ambiguous = self._pick(self.by_stem[key], raw)
                if asset:
                    found.append((asset, 0.6 * (0.8 if ambiguous else 1.0), method))

        if not found:
            return Mapping(None, 0.0, "unmapped", raw.source_start,
                           [f"no catalogued media matches {raw.name or url_base!r}"])
        asset, conf, method = found[0]
        notes: list[str] = []
        others = {a.id for a, _, _ in found[1:]} - {asset.id}
        if others:
            conf *= 0.7
            notes.append("clip name and media path point to different files; "
                         f"used {method} match {asset.filename}")
        start, tc_notes, used_tc = self._file_offset(asset, raw)
        notes += tc_notes
        if used_tc:
            method += "+timecode"
        if not self._fits(asset, raw):
            conf *= 0.4
            notes.append(
                f"source range {start:.2f}-{start + raw.source_duration:.2f}s falls outside "
                f"{asset.filename} ({asset.duration_seconds or 0:.2f}s)"
            )
        return Mapping(asset, round(conf, 3), method, start, notes)


@dataclass
class ImportReport:
    timeline: ReferenceTimeline
    decisions: list[EditDecision]
    unmapped: list[str]
    low_confidence: list[str]

    def summary(self) -> str:
        mapped = sum(1 for d in self.decisions if d.media_asset_id)
        return (
            f"{self.timeline.name}: {len(self.decisions)} clips "
            f"({mapped} mapped, {len(self.unmapped)} unmapped, "
            f"{len(self.low_confidence)} low-confidence), "
            f"{self.timeline.duration_seconds or 0:.1f}s, "
            f"status={self.timeline.import_status.value}"
        )


def inspect_timeline(path: Path, *, rate: float | None = None,
                     sequence: str | None = None) -> dict[str, object]:
    raw = read_timeline(path, rate=rate, sequence=sequence)
    return {
        "name": raw.name,
        "format": raw.source_format,
        "frame_rate": raw.frame_rate,
        "duration_seconds": round(raw.duration, 3),
        "video_tracks": raw.video_tracks,
        "audio_tracks": raw.audio_tracks,
        "video_clips": sum(1 for c in raw.clips if c.track_kind == TrackKind.VIDEO),
        "audio_clips": sum(1 for c in raw.clips if c.track_kind == TrackKind.AUDIO),
        "transitions": sum(1 for c in raw.clips if c.transition_in),
        "speed_changes": sum(1 for c in raw.clips if abs(c.speed - 1.0) > 1e-3),
        "markers": raw.markers,
        "media": sorted({basename_of(url_to_path(c.target_url)) or c.name or "?"
                         for c in raw.clips}),
        "warnings": raw.warnings,
    }


def _decisions(raw: RawTimeline, index: MediaIndex, timeline_id: str
               ) -> tuple[list[EditDecision], list[str], list[str]]:
    prefer_name = raw.source_format == "cmx_3600"  # EDL URLs come from comments; names win
    decisions, unmapped, low = [], [], []
    for clip in raw.clips:
        mapping = index.resolve(clip, prefer_name=prefer_name)
        label = clip.name or basename_of(url_to_path(clip.target_url)) or "?"
        if mapping.asset is None and not clip.generator_kind:
            unmapped.append(label)
        elif mapping.asset is not None and mapping.confidence < MIN_CONFIDENCE:
            low.append(f"{label}: {'; '.join(mapping.notes) or mapping.method}")
        decisions.append(
            EditDecision(
                id=new_id("ed"),
                reference_timeline_id=timeline_id,
                media_asset_id=mapping.asset.id if mapping.asset else None,
                source_name=clip.name,
                source_path_hint=url_to_path(clip.target_url),
                source_start_seconds=round(mapping.source_start, 4),
                source_end_seconds=round(mapping.source_start + clip.source_duration, 4),
                timeline_start_seconds=round(clip.timeline_start, 4),
                timeline_end_seconds=round(clip.timeline_end, 4),
                track_kind=clip.track_kind,
                track_index=clip.track_index,
                track_name=clip.track_name,
                order_index=clip.order_index,
                speed=clip.speed,
                transition_in=clip.transition_in,
                transition_out=clip.transition_out,
                effects=clip.effects,
                mapping_confidence=mapping.confidence,
                mapping_method=mapping.method + ("+nested" if clip.nested else ""),
                provenance=Provenance.TIMELINE,
            )
        )
    return decisions, unmapped, low


def _remove_existing(ws: Workspace, project: Project, original: str) -> None:
    for old in ws.repo.list(ReferenceTimeline, project_id=project.id):
        if old.original_path == original:
            remove_timeline(ws, old.id)


def remove_timeline(ws: Workspace, timeline_id: str) -> None:
    with ws.repo.transaction():
        ws.repo.delete_where(EditDecision, reference_timeline_id=timeline_id)
        ws.repo.delete_where(EditExample, reference_timeline_id=timeline_id)
        ws.repo.delete(ReferenceTimeline, timeline_id)


def import_timeline(
    ws: Workspace,
    project: Project,
    path: Path,
    *,
    rate: float | None = None,
    sequence: str | None = None,
    render_asset_id: str | None = None,
) -> ImportReport:
    path = normalize_path(path)
    if not path.exists():
        raise TimelineImportError(f"{path} does not exist")
    if rate is None and path.suffix.lower() == ".edl":
        rates = [a.fps for a in ws.assets(project.id, usable_only=True) if a.fps]
        if not rates:
            raise TimelineImportError("EDL import needs --rate (no footage frame rate to infer)")
        rate = round(Counter(rates).most_common(1)[0][0], 3)
    raw = read_timeline(path, rate=rate, sequence=sequence)
    timeline_id = new_id("tl")
    index = MediaIndex(ws.assets(project.id))
    decisions, unmapped, low = _decisions(raw, index, timeline_id)

    # Keep a copy so the import stays reproducible if the export is moved or deleted.
    stored = ws.cache_path("imports", timeline_id, path.name)
    if path.is_dir():
        shutil.copytree(path, stored)
    else:
        shutil.copy2(path, stored)

    warnings = list(raw.warnings)
    if rate is not None and raw.source_format == "cmx_3600":
        warnings.append(f"EDL read at {rate} fps")
    if unmapped:
        counts: dict[str, int] = {}
        for name in unmapped:
            counts[name] = counts.get(name, 0) + 1
        warnings.append("unmapped clips: " + ", ".join(
            f"{n} (x{c})" if c > 1 else n for n, c in sorted(counts.items())))
    warnings += [f"low-confidence mapping: {item}" for item in low]
    has_unsupported = any(not e.supported for d in decisions for e in d.effects)
    status = ImportStatus.PARTIAL if (unmapped or low or has_unsupported) else ImportStatus.COMPLETE

    timeline = ReferenceTimeline(
        id=timeline_id,
        project_id=project.id,
        name=raw.name,
        source_format=raw.source_format,
        raw_import_path=str(stored),
        original_path=str(path),
        import_status=status,
        frame_rate=raw.frame_rate,
        duration_seconds=round(raw.duration, 4),
        video_track_count=raw.video_tracks,
        audio_track_count=raw.audio_tracks,
        provenance=Provenance.TIMELINE,
        render_asset_id=render_asset_id,
        warnings=warnings,
    )
    _remove_existing(ws, project, str(path))
    with ws.repo.transaction():
        ws.repo.save(timeline)
        ws.repo.save_many(decisions)
    return ImportReport(timeline, decisions, unmapped, low)


def import_rendered_reference(ws: Workspace, project: Project, asset: MediaAsset) -> ImportReport:
    """Create a limited reference from a finished video when no timeline exists.

    Cuts come from shot detection on the render, so they are observations about the
    output, not the creator's actual decisions: dissolves may be missed or split, and the
    source footage is unknown. Everything derived from it is labelled rendered_output.
    """
    if asset.role != MediaRole.REFERENCE_RENDER:
        raise TimelineImportError(f"{asset.filename} is not a reference_render asset")
    if not asset.stage_complete("segments"):
        raise TimelineImportError(f"run 'ave analyze' on {asset.filename} first (segments)")
    shots = sorted(ws.repo.list(Shot, media_asset_id=asset.id), key=lambda s: s.index)
    timeline_id = new_id("tl")
    decisions = [
        EditDecision(
            id=new_id("ed"),
            reference_timeline_id=timeline_id,
            media_asset_id=asset.id,
            source_name=asset.filename,
            source_path_hint=asset.path,
            source_start_seconds=s.source_start_seconds,
            source_end_seconds=s.source_end_seconds,
            timeline_start_seconds=s.source_start_seconds,
            timeline_end_seconds=s.source_end_seconds,
            track_kind=TrackKind.VIDEO,
            track_index=1,
            order_index=i,
            mapping_confidence=1.0,
            mapping_method="detected_cut",
            provenance=Provenance.RENDERED_OUTPUT,
        )
        for i, s in enumerate(shots)
    ]
    for old in ws.repo.list(ReferenceTimeline, project_id=project.id):
        if old.render_asset_id == asset.id and old.provenance == Provenance.RENDERED_OUTPUT:
            remove_timeline(ws, old.id)
    timeline = ReferenceTimeline(
        id=timeline_id,
        project_id=project.id,
        name=f"{asset.filename} (rendered)",
        source_format="rendered_video",
        raw_import_path=asset.path,
        import_status=ImportStatus.PARTIAL,
        frame_rate=asset.fps,
        duration_seconds=asset.duration_seconds,
        video_track_count=1,
        audio_track_count=1 if asset.has_audio else 0,
        provenance=Provenance.RENDERED_OUTPUT,
        render_asset_id=asset.id,
        warnings=[
            "derived from a rendered video: cut points are detected, transitions and "
            "overlays are not known, and source footage selection cannot be inferred",
        ],
    )
    with ws.repo.transaction():
        ws.repo.save(timeline)
        ws.repo.save_many(decisions)
    return ImportReport(timeline, decisions, [], [])
