"""Reference timeline import: relink clips to catalogued media and persist edit decisions.

Mapping is explicit about uncertainty. Every decision records how its media was found
(exact path, file name, clip name, stem) and a confidence. Clips that cannot be mapped
are kept with ``media_asset_id=None`` and reported, never silently dropped.

Re-importing the same file (same ``original_path``) updates that reference in place: it
keeps its id, its decisions are replaced and any examples a profile built from it are
rebuilt, so profiles (``source_timeline_ids``) and eval holdout ids keep working.

EDL source times are absolute source timecode: they are made relative to the file's start
timecode whenever that reading fits the file, and taken as file time otherwise.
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


def _path_key(path: str | None) -> str | None:
    """Catalog lookup key for a media path read from a timeline file (None if unusable).

    The path comes from the file, not the user: '~nosuchuser/x' or an embedded NUL make
    path resolution raise, and such a clip is simply not matched by path.
    """
    if not path:
        return None
    try:
        return str(normalize_path(path))
    except (RuntimeError, ValueError, OSError):
        return None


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
    def _range_fits(asset: MediaAsset, start: float, raw: RawClip) -> bool:
        tol = max(0.1, 2.0 / (asset.fps or 25.0))
        return start >= -tol and start + raw.source_duration <= (asset.duration_seconds or 0) + tol

    @classmethod
    def _file_offset(cls, asset: MediaAsset, raw: RawClip) -> tuple[float, list[str], bool, bool]:
        """Seconds into the file, notes, whether the start timecode was used, and whether
        the raw and the timecode-relative reading both fitted the file (ambiguous)."""
        notes: list[str] = []
        tc = parse_timecode(asset.start_timecode, asset.fps) if asset.start_timecode else None
        start = raw.source_start - (raw.available_start or 0.0)
        use_tc = ambiguous = False
        if tc:
            relative_fits = cls._range_fits(asset, start - tc, raw)
            raw_fits = cls._range_fits(asset, start, raw)
            if raw.available_start is None:
                # EDLs carry absolute source timecode, so the file-relative reading wins
                # whenever it fits, even when the raw value fits too (small or record-run
                # timecode). Zero-based EDLs from some tools still map through the raw value.
                use_tc = relative_fits or (not raw_fits and start - tc >= 0)
                ambiguous = relative_fits and raw_fits
            else:
                # The reference's available range already gives media time; the timecode
                # is only a fallback for writers that put absolute timecode in source ranges.
                use_tc = start + raw.source_duration > (asset.duration_seconds or 0.0) + 0.25 \
                    and start - tc >= 0
        if use_tc and tc:
            start -= tc
            notes.append(f"source time converted using start timecode {asset.start_timecode}")
            if ambiguous:
                notes.append("the source time also fits the file without the timecode offset")
        return start, notes, use_tc, ambiguous

    def _fits(self, asset: MediaAsset, raw: RawClip) -> bool:
        return self._range_fits(asset, self._file_offset(asset, raw)[0], raw)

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
        key = _path_key(path)
        if key is not None and key in self.by_path:
            found.append((self._canon(self.by_path[key]), 1.0, "path"))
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
        start, tc_notes, used_tc, ambiguous = self._file_offset(asset, raw)
        notes += tc_notes
        if used_tc:
            method += "+timecode"
        if ambiguous:
            conf *= 0.9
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
    # Re-importing the same file (e.g. after ingesting missing footage) updates that
    # reference in place: profiles (source_timeline_ids) and eval holdouts keep its id.
    existing = [t for t in ws.repo.list(ReferenceTimeline, project_id=project.id)
                if t.original_path == str(path)]
    timeline_id = existing[0].id if existing else new_id("tl")
    if existing and render_asset_id is None:
        render_asset_id = existing[0].render_asset_id
    index = MediaIndex(ws.assets(project.id))
    decisions, unmapped, low = _decisions(raw, index, timeline_id)

    # Keep a copy so the import stays reproducible if the export is moved or deleted.
    stored = ws.cache_path("imports", timeline_id, path.name)
    if path.is_dir():
        shutil.rmtree(stored, ignore_errors=True)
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
    # Profiles built from this timeline hold examples of its old decisions; rebuild them so
    # they keep working (profile statistics refresh on the next 'profile build').
    had_examples = bool(existing) and bool(
        ws.repo.list(EditExample, reference_timeline_id=timeline_id))
    with ws.repo.transaction():  # replace and save together: a crash never loses the reference
        for old in existing:
            ws.repo.delete_where(EditDecision, reference_timeline_id=old.id)
            ws.repo.delete_where(EditExample, reference_timeline_id=old.id)
            if old.id != timeline_id:
                ws.repo.delete(ReferenceTimeline, old.id)
        ws.repo.save(timeline)
        ws.repo.save_many(decisions)
        if had_examples:
            from ai_video_editor.style.examples import rebuild_examples
            from ai_video_editor.style.statistics import load_context

            rebuild_examples(ws, [load_context(ws, timeline)])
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
