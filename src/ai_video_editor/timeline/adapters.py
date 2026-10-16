"""Read editor timelines through OpenTimelineIO and flatten them into raw clip records.

This module knows nothing about the catalog; ``timeline.importer`` maps the raw clips to
media assets. Conventions:

- Timeline time is 0-based seconds from the start of the sequence (record timecode
  offsets such as 01:00:00:00 are removed).
- ``source_start`` is in the media reference's own time. When the reference declares an
  ``available_range`` its start is reported as ``available_start`` so the importer can
  convert to seconds-into-file; EDLs carry absolute source timecode with no available
  range, which the importer resolves with the asset's start timecode.
- With a ``LinearTimeWarp`` of ``s``, a clip occupying ``d`` timeline seconds consumes
  ``d * s`` seconds of source (OTIO's convention: the source range start is in media
  time, the duration in clip time).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

from ai_video_editor.domain.models import EffectInfo, TrackKind, Transition, TransitionType
from ai_video_editor.errors import TimelineImportError

FORMAT_BY_SUFFIX = {
    ".otio": "otio_json",
    ".otioz": "otioz",
    ".otiod": "otiod",
    ".xml": "fcp_xml",
    ".fcpxml": "fcpx_xml",
    ".fcpxmld": "fcpx_xml",
    ".edl": "cmx_3600",
}


@dataclass
class RawClip:
    track_kind: TrackKind
    track_index: int
    track_name: str | None
    order_index: int
    name: str | None
    target_url: str | None
    generator_kind: str | None
    source_start: float
    timeline_start: float
    timeline_end: float
    speed: float = 1.0
    available_start: float | None = None
    transition_in: Transition | None = None
    transition_out: Transition | None = None
    effects: list[EffectInfo] = field(default_factory=list)
    nested: bool = False

    @property
    def timeline_duration(self) -> float:
        return self.timeline_end - self.timeline_start

    @property
    def source_duration(self) -> float:
        return self.timeline_duration * self.speed


@dataclass
class RawTimeline:
    name: str
    source_format: str
    path: str
    frame_rate: float | None
    clips: list[RawClip]
    video_tracks: int
    audio_tracks: int
    markers: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max((c.timeline_end for c in self.clips), default=0.0)


def detect_format(path: Path) -> str:
    fmt = FORMAT_BY_SUFFIX.get(path.suffix.lower())
    if fmt is None:
        supported = ", ".join(sorted(FORMAT_BY_SUFFIX))
        raise TimelineImportError(
            f"unsupported timeline file '{path.name}'. Export one of: {supported} "
            "(.otio from Resolve, FCP 7 XML from Premiere/Resolve, .fcpxml from Final Cut, "
            "or a CMX 3600 EDL)."
        )
    return fmt


def url_to_path(url: str | None) -> str | None:
    """Turn a media URL (file://, Windows path, plain path) into a path string."""
    if not url:
        return None
    if url.startswith("file:"):
        parsed = urlparse(url)
        path = unquote(parsed.path)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            path = f"//{parsed.netloc}{path}"
        # file:///C:/x -> /C:/x
        if len(path) > 2 and path[0] == "/" and path[2] == ":":
            path = path[1:]
        return path
    return unquote(url)


def basename_of(path: str | None) -> str | None:
    if not path:
        return None
    return path.replace("\\", "/").rstrip("/").split("/")[-1] or None


def _transition(item, at_start: bool, at_end: bool) -> Transition:
    name = (item.name or "").lower()
    ttype = str(item.transition_type or "")
    duration = item.in_offset.to_seconds() + item.out_offset.to_seconds()
    if at_start:
        kind = TransitionType.FADE_IN
    elif at_end:
        kind = TransitionType.FADE_OUT
    elif "black" in name or "dip" in name:
        kind = TransitionType.DIP_TO_BLACK
    elif "dissolve" in ttype.lower() or "dissolve" in name or "cross" in name:
        kind = TransitionType.CROSSFADE
    else:
        kind = TransitionType.OTHER
    return Transition(type=kind, duration_seconds=round(duration, 4),
                      raw_name=item.name or ttype or None)


def read_timeline(
    path: Path, *, rate: float | None = None, sequence: str | None = None
) -> RawTimeline:
    try:
        import opentimelineio as otio
    except ImportError as exc:  # pragma: no cover - core dependency
        raise TimelineImportError("opentimelineio is not installed") from exc

    fmt = detect_format(path)
    warnings: list[str] = []
    kwargs = {}
    if fmt == "cmx_3600":
        if rate is None:
            raise TimelineImportError("EDL import needs the timeline frame rate (--rate)")
        kwargs["rate"] = rate
    try:
        result = otio.adapters.read_from_file(str(path), adapter_name=fmt, **kwargs)
    except Exception as exc:
        raise TimelineImportError(f"could not read {path.name} as {fmt}: {exc}") from exc

    if isinstance(result, otio.schema.Timeline):
        timelines = [result]
    else:
        timelines = list(result.find_children(descended_from_type=otio.schema.Timeline))
    if not timelines:
        raise TimelineImportError(f"{path.name} contains no timeline/sequence")
    if sequence is not None:
        named = [t for t in timelines if t.name == sequence]
        if not named:
            names = ", ".join(repr(t.name) for t in timelines)
            raise TimelineImportError(f"no sequence named {sequence!r}; found {names}")
        timeline = named[0]
    else:
        timeline = timelines[0]
        if len(timelines) > 1:
            warnings.append(
                f"{len(timelines)} sequences found; imported {timeline.name!r} "
                "(use --sequence to choose)"
            )

    clips: list[RawClip] = []
    counters = {TrackKind.VIDEO: 0, TrackKind.AUDIO: 0}
    markers = 0
    unsupported: dict[str, int] = {}
    frame_rate: float | None = rate

    def kind_of(track) -> TrackKind | None:
        if track.kind == otio.schema.TrackKind.Video:
            return TrackKind.VIDEO
        if track.kind == otio.schema.TrackKind.Audio:
            return TrackKind.AUDIO
        return None

    def visit_track(
        track, kind: TrackKind, index: int, offset: float,
        window: tuple[float, float] | None, nested: bool,
    ) -> None:
        nonlocal markers, frame_rate
        items = list(track)
        first_clip_idx = next(
            (i for i, it in enumerate(items) if not isinstance(it, otio.schema.Transition)), None
        )
        last_clip_idx = max(
            (i for i, it in enumerate(items) if not isinstance(it, otio.schema.Transition)),
            default=None,
        )
        prev_clip: RawClip | None = None
        pending_in: Transition | None = None
        for i, item in enumerate(items):
            markers += len(getattr(item, "markers", []) or [])
            if isinstance(item, otio.schema.Transition):
                at_start = first_clip_idx is None or i < first_clip_idx
                at_end = last_clip_idx is not None and i > last_clip_idx
                trans = _transition(item, at_start, at_end)
                if prev_clip is not None and not at_start:
                    prev_clip.transition_out = trans
                pending_in = trans if not at_end else None
                continue
            if isinstance(item, otio.schema.Gap):
                prev_clip, pending_in = None, None
                continue
            rng = track.range_of_child(item)
            start = rng.start_time.to_seconds()
            end = start + rng.duration.to_seconds()
            if frame_rate is None:
                frame_rate = rng.duration.rate
            # Nested content is clipped to the parent's trim.
            if window is not None and (end <= window[0] or start >= window[1]):
                continue
            if isinstance(item, otio.schema.Clip):
                clip = _clip_from_item(item, kind, index, track, start, end, offset, window,
                                       nested, unsupported)
                if clip is None:
                    continue
                clip.transition_in = pending_in
                pending_in = None
                clips.append(clip)
                prev_clip = clip
            elif isinstance(item, otio.schema.Stack | otio.schema.Track):
                # Nested sequence / compound clip: flatten its tracks of the same kind.
                trim = item.trimmed_range()
                inner_window = (
                    trim.start_time.to_seconds(), trim.end_time_exclusive().to_seconds()
                )
                inner_offset = offset + start - inner_window[0]
                sub_tracks = [item] if isinstance(item, otio.schema.Track) else list(item)
                same_kind = [t for t in sub_tracks if kind_of(t) == kind]
                if not same_kind:
                    continue
                warnings.append(f"nested sequence {item.name!r} flattened onto {kind.value} "
                                f"track {index}")
                for k, sub in enumerate(same_kind):
                    visit_track(sub, kind, index + k, inner_offset, inner_window, True)
                pending_in = None
                prev_clip = None
            else:
                warnings.append(f"skipped unsupported item {type(item).__name__} "
                                f"{getattr(item, 'name', '')!r}")

    for track in timeline.tracks:
        kind = kind_of(track)
        if kind is None:
            warnings.append(f"skipped track {track.name!r} of kind {track.kind!r}")
            continue
        counters[kind] += 1
        visit_track(track, kind, counters[kind], 0.0, None, False)

    for name, count in sorted(unsupported.items()):
        warnings.append(f"unsupported effect {name!r} on {count} clip(s); recorded, not applied")

    for kind in (TrackKind.VIDEO, TrackKind.AUDIO):
        ordered = sorted((c for c in clips if c.track_kind == kind),
                         key=lambda c: (c.track_index, c.timeline_start))
        for n, clip in enumerate(ordered):
            clip.order_index = n

    return RawTimeline(
        name=timeline.name or path.stem,
        source_format=fmt,
        path=str(path),
        frame_rate=frame_rate,
        clips=clips,
        video_tracks=counters[TrackKind.VIDEO],
        audio_tracks=counters[TrackKind.AUDIO],
        markers=markers,
        warnings=warnings,
    )


def _clip_from_item(
    item, kind: TrackKind, index: int, track, start: float, end: float, offset: float,
    window: tuple[float, float] | None, nested: bool, unsupported: dict[str, int],
) -> RawClip | None:
    import opentimelineio as otio

    ref = item.media_reference
    target_url = getattr(ref, "target_url", None)
    generator_kind = getattr(ref, "generator_kind", None) if isinstance(
        ref, otio.schema.GeneratorReference) else None
    available = getattr(ref, "available_range", None)
    src_range = item.trimmed_range()
    src_start = src_range.start_time.to_seconds()

    speed = 1.0
    effects: list[EffectInfo] = []
    for effect in item.effects:
        if isinstance(effect, otio.schema.FreezeFrame):
            effects.append(EffectInfo(name="FreezeFrame", kind="time", supported=False))
            unsupported["FreezeFrame"] = unsupported.get("FreezeFrame", 0) + 1
        elif isinstance(effect, otio.schema.LinearTimeWarp):
            speed *= float(effect.time_scalar)
            effects.append(EffectInfo(name="LinearTimeWarp", kind="time", supported=True,
                                      parameters={"time_scalar": effect.time_scalar}))
        else:
            name = effect.effect_name or effect.name or type(effect).__name__
            effects.append(EffectInfo(name=name, kind="other", supported=False))
            unsupported[name] = unsupported.get(name, 0) + 1
    if speed <= 0:
        speed = 1.0

    if window is not None:
        clipped_start, clipped_end = max(start, window[0]), min(end, window[1])
        src_start += (clipped_start - start) * speed
        start, end = clipped_start, clipped_end

    return RawClip(
        track_kind=kind,
        track_index=index,
        track_name=track.name or None,
        order_index=0,
        name=item.name or None,
        target_url=target_url,
        generator_kind=generator_kind,
        source_start=src_start,
        timeline_start=round(offset + start, 6),
        timeline_end=round(offset + end, 6),
        speed=speed,
        available_start=available.start_time.to_seconds() if available is not None else None,
        effects=effects,
        nested=nested,
    )
