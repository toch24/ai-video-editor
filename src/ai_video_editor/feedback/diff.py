"""Compare a revised plan, or an edited NLE timeline, with the plan it came from.

Matching is per track and needs the same media asset. A clip id carried over from the
original (a correction revision, or ``ai_video_editor`` metadata that survived the NLE
round trip) is trusted first; everything else is matched greedily, best first, by the
overlap of source ranges (IoU >= 0.3). Matched V1 clips that are not part of the longest
increasing subsequence of original positions are flagged as reordered, so moving one
clip never marks its neighbours as moved too.

Re-importing an edited timeline builds a proper revision: V1 from the first video track,
V2 from the others, M1 from audio clips of music assets (or on audio tracks 2+). NLEs
place a crossfade's cut in the middle of the transition while the plan model overlaps
the incoming clip by the full duration, so handles are added back from the transition's
in/out offsets. The editor's dissolve lengths are kept (the planner's 0.45 x clip clamp is
undone), so the revision has the edit's cut points and length. Clips that cannot be
mapped to catalogued media are reported, never silently dropped.
"""

from __future__ import annotations

import bisect
import itertools
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_video_editor.domain.common import new_id, utcnow
from ai_video_editor.domain.models import (
    FeedbackEvent,
    FeedbackType,
    MediaAsset,
    MediaRole,
    Project,
    Shot,
    TrackKind,
    TransitionType,
)
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlanTransition, Track
from ai_video_editor.errors import TimelineImportError
from ai_video_editor.feedback.corrections import (
    ALREADY_APPLIED,
    MIN_TRANSITION,
    _best_shot,
    event_context,
    finalize_revision,
    first_free_ids,
    identical_revision,
    persist_revision,
    relayout,
)
from ai_video_editor.timeline.adapters import (
    RawClip,
    basename_of,
    detect_format,
    load_otio,
    read_timeline,
)
from ai_video_editor.timeline.export import EDL_DIP_MARKER
from ai_video_editor.timeline.importer import MIN_CONFIDENCE, Mapping, MediaIndex
from ai_video_editor.workspace import Workspace

MIN_IOU = 0.3
TRANSITION_FRAMES = 2  # exported transitions are rounded to whole frames on both sides
_COMMENT_HINT = re.compile(r"ave_clip=(?P<plan>[\w-]+)/(?P<clip>[\w-]+)")


class DiffKind(StrEnum):
    KEEP = "keep"
    TRIM = "trim"
    REORDER = "reorder"
    TRANSITION = "transition"
    SPEED = "speed"
    REJECT = "reject"
    ADD = "add"
    REPLACE = "replace"


FEEDBACK_TYPE = {
    DiffKind.KEEP: FeedbackType.KEEP, DiffKind.TRIM: FeedbackType.TRIM,
    DiffKind.REORDER: FeedbackType.REORDER, DiffKind.TRANSITION: FeedbackType.TRANSITION,
    DiffKind.SPEED: FeedbackType.SPEED, DiffKind.REJECT: FeedbackType.REJECT,
    DiffKind.ADD: FeedbackType.ADD, DiffKind.REPLACE: FeedbackType.REPLACE,
}


class DiffEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: DiffKind
    track: Track
    original_clip_id: str | None = None
    revised_clip_id: str | None = None
    media_asset_id: str | None = None
    revised_media_asset_id: str | None = None
    original_index: int | None = None  # V1 position in the original plan
    revised_index: int | None = None  # V1 position in the revised plan
    matched_by: Literal["clip_id", "overlap"] | None = None
    iou: float | None = None
    detail: str = ""
    original: dict[str, Any] | None = None
    revised: dict[str, Any] | None = None


class PlanDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_plan_id: str
    revised_plan_id: str | None = None
    original_program_seconds: float
    revised_program_seconds: float
    entries: list[DiffEntry] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    summary: str = ""
    warnings: list[str] = Field(default_factory=list)

    def of_kind(self, kind: DiffKind) -> list[DiffEntry]:
        return [e for e in self.entries if e.kind == kind]


# ---------------------------------------------------------------------- matching


def source_iou(a: PlanClip, b: PlanClip) -> float:
    inter = min(a.source_end_seconds, b.source_end_seconds) - max(
        a.source_start_seconds, b.source_start_seconds)
    union = max(a.source_end_seconds, b.source_end_seconds) - min(
        a.source_start_seconds, b.source_start_seconds)
    return max(0.0, inter) / union if union > 0 else 0.0


@dataclass
class _Match:
    original: PlanClip
    revised: PlanClip
    by: Literal["clip_id", "overlap"]
    iou: float


def match_clips(original: EditPlan, revised: EditPlan, hints: dict[str, str]
                ) -> dict[str, _Match]:
    """Original clip id -> match. ``hints`` maps revised clip ids to original clip ids."""
    matches: dict[str, _Match] = {}
    for track in Track:
        orig = original.track_clips(track)
        rev = revised.track_clips(track)
        o_by_id = {c.id: c for c in orig}
        taken_r: set[str] = set()
        hinted = []
        for j, r in enumerate(rev):
            o = o_by_id.get(hints.get(r.id, ""))
            if o is not None and o.media_asset_id == r.media_asset_id:
                hinted.append((-source_iou(o, r), orig.index(o), j, o, r))
        for neg_iou, _, _, o, r in sorted(hinted, key=lambda h: h[:3]):
            if o.id not in matches and r.id not in taken_r:
                matches[o.id] = _Match(o, r, "clip_id", round(-neg_iou, 4))
                taken_r.add(r.id)
        pairs = []
        for i, o in enumerate(orig):
            if o.id in matches:
                continue
            for j, r in enumerate(rev):
                if r.id in taken_r or r.media_asset_id != o.media_asset_id:
                    continue
                iou = source_iou(o, r)
                if iou >= MIN_IOU:
                    pairs.append((-iou, i, j, o, r))
        for neg_iou, _, _, o, r in sorted(pairs, key=lambda p: p[:3]):
            if o.id not in matches and r.id not in taken_r:
                matches[o.id] = _Match(o, r, "overlap", round(-neg_iou, 4))
                taken_r.add(r.id)
    return matches


def longest_increasing_subsequence(values: list[int]) -> set[int]:
    """Positions (into ``values``) of one longest strictly increasing subsequence."""
    tails: list[int] = []  # values
    tail_pos: list[int] = []  # positions of those values
    parent = [-1] * len(values)
    for i, v in enumerate(values):
        k = bisect.bisect_left(tails, v)
        if k == len(tails):
            tails.append(v)
            tail_pos.append(i)
        else:
            tails[k] = v
            tail_pos[k] = i
        parent[i] = tail_pos[k - 1] if k > 0 else -1
    out: set[int] = set()
    i = tail_pos[-1] if tail_pos else -1
    while i >= 0:
        out.add(i)
        i = parent[i]
    return out


# ---------------------------------------------------------------------- diff


def _dump(clip: PlanClip, index: int | None) -> dict[str, Any]:
    data = clip.model_dump(mode="json")
    if index is not None:
        data["order_index"] = index
    return data


def _trans_text(t: PlanTransition) -> str:
    return "cut" if t.type == "cut" else f"{t.type} {t.duration_seconds:.2f}s"


def diff_plans(original: EditPlan, revised: EditPlan, *, hints: dict[str, str] | None = None,
               use_clip_ids: bool | None = None, fps: float | None = None) -> PlanDiff:
    """Classify every clip of ``original`` against ``revised``.

    ``use_clip_ids`` (default: when ``revised`` is ``original`` or a revision of it)
    treats equal clip ids on the same asset as the same clip.
    """
    if use_clip_ids is None:
        use_clip_ids = original.id in (revised.parent_plan_id, revised.id)
    all_hints = {c.id: c.id for c in revised.clips} if use_clip_ids else {}
    all_hints |= hints or {}
    frame = 1.0 / (fps or original.output.fps)
    matches = match_clips(original, revised, all_hints)
    o_v1 = original.track_clips(Track.V1)
    r_v1 = revised.track_clips(Track.V1)
    o_idx = {c.id: i for i, c in enumerate(o_v1)}
    r_idx = {c.id: i for i, c in enumerate(r_v1)}
    by_revised = {m.revised.id: m for m in matches.values()}

    # Reordering: matched V1 clips outside the LIS of original positions moved.
    seq = [m for r in r_v1 if (m := by_revised.get(r.id)) and m.original.track == Track.V1]
    stay = longest_increasing_subsequence([o_idx[m.original.id] for m in seq])
    moved = {m.original.id for k, m in enumerate(seq) if k not in stay}

    entries: list[DiffEntry] = []
    for track in Track:
        orig = original.track_clips(track)
        rev = revised.track_clips(track)
        rejects: list[PlanClip] = []
        track_entries: list[DiffEntry] = []
        for o in orig:
            m = matches.get(o.id)
            if m is None:
                rejects.append(o)
                continue
            track_entries += _matched_entries(m, o_idx.get(o.id), r_idx.get(m.revised.id),
                                              moved, frame)
        matched_r = {m.revised.id for m in matches.values()}
        adds = [r for r in rev if r.id not in matched_r]
        replaced: list[tuple[PlanClip, PlanClip]] = []
        if track == Track.V1:
            replaced = _pair_replacements(o_v1, r_v1, rejects, adds, matches, by_revised)
            gone = {o.id for o, _ in replaced} | {r.id for _, r in replaced}
            rejects = [o for o in rejects if o.id not in gone]
            adds = [r for r in adds if r.id not in gone]
        for o, r in replaced:
            track_entries.append(DiffEntry(
                kind=DiffKind.REPLACE, track=track, original_clip_id=o.id, revised_clip_id=r.id,
                media_asset_id=o.media_asset_id, revised_media_asset_id=r.media_asset_id,
                original_index=o_idx.get(o.id), revised_index=r_idx.get(r.id),
                detail=f"{o.id} replaced by {r.id} ({r.timeline_duration:.2f}s from "
                       f"{r.source_start_seconds:.2f}s)",
                original=_dump(o, o_idx.get(o.id)), revised=_dump(r, r_idx.get(r.id))))
        for o in rejects:
            track_entries.append(DiffEntry(
                kind=DiffKind.REJECT, track=track, original_clip_id=o.id,
                media_asset_id=o.media_asset_id, original_index=o_idx.get(o.id),
                detail=f"{o.id} removed ({o.timeline_duration:.2f}s at "
                       f"{o.timeline_start_seconds:.2f}s)",
                original=_dump(o, o_idx.get(o.id))))
        for r in adds:
            track_entries.append(DiffEntry(
                kind=DiffKind.ADD, track=track, revised_clip_id=r.id,
                media_asset_id=r.media_asset_id, revised_index=r_idx.get(r.id),
                detail=f"{r.id} added ({r.timeline_duration:.2f}s at "
                       f"{r.timeline_start_seconds:.2f}s)",
                revised=_dump(r, r_idx.get(r.id))))
        entries += sorted(track_entries, key=_entry_order)
    return _finish(original, revised, entries)


def _entry_order(e: DiffEntry) -> tuple[float, float, str]:
    o = (e.original or {}).get("timeline_start_seconds")
    r = (e.revised or {}).get("timeline_start_seconds")
    first = o if o is not None else r
    return (first if first is not None else 0.0, 0.0 if o is not None else 1.0,
            e.original_clip_id or e.revised_clip_id or "")


def _matched_entries(m: _Match, oi: int | None, ri: int | None, moved: set[str],
                     frame: float) -> list[DiffEntry]:
    o, r = m.original, m.revised
    base: dict[str, Any] = {"track": o.track, "original_clip_id": o.id, "revised_clip_id": r.id,
            "media_asset_id": o.media_asset_id, "original_index": oi, "revised_index": ri,
            "matched_by": m.by, "iou": m.iou, "original": _dump(o, oi), "revised": _dump(r, ri)}
    out: list[DiffEntry] = []
    tol = frame * max(1.0, o.speed, r.speed) + 1e-6
    d_in = r.source_start_seconds - o.source_start_seconds
    d_out = r.source_end_seconds - o.source_end_seconds
    if abs(d_in) > tol or abs(d_out) > tol:
        out.append(DiffEntry(kind=DiffKind.TRIM, detail=(
            f"{o.id} trimmed: in {d_in:+.2f}s, out {d_out:+.2f}s "
            f"({o.timeline_duration:.2f}s -> {r.timeline_duration:.2f}s)"), **base))
    if abs(r.speed - o.speed) > 1e-3:
        out.append(DiffEntry(kind=DiffKind.SPEED,
                             detail=f"{o.id} speed {o.speed:g} -> {r.speed:g}", **base))
    if o.track == Track.V1:
        ot, rt = o.transition_in, r.transition_in
        if ot.type != rt.type or (ot.type != "cut" and abs(
                ot.duration_seconds - rt.duration_seconds) > TRANSITION_FRAMES * frame + 1e-6):
            out.append(DiffEntry(kind=DiffKind.TRANSITION, detail=(
                f"{o.id} transition {_trans_text(ot)} -> {_trans_text(rt)}"), **base))
        if o.id in moved:
            out.append(DiffEntry(kind=DiffKind.REORDER,
                                 detail=f"{o.id} moved from position {oi} to {ri}", **base))
    if not out:
        detail = f"{o.id} kept"
        shift = r.timeline_start_seconds - o.timeline_start_seconds
        if o.track != Track.V1 and abs(shift) > frame + 1e-6:
            detail += f", moved {shift:+.2f}s on {o.track.value}"
        out.append(DiffEntry(kind=DiffKind.KEEP, detail=detail, **base))
    return out


def _pair_replacements(o_v1: list[PlanClip], r_v1: list[PlanClip], rejects: list[PlanClip],
                       adds: list[PlanClip], matches: dict[str, _Match],
                       by_revised: dict[str, _Match]) -> list[tuple[PlanClip, PlanClip]]:
    """A removed and an added V1 clip in the same slot (same preceding matched clip)."""
    def anchors(clips: list[PlanClip], key: Callable[[PlanClip], str | None]
                ) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        last: str | None = None
        for c in clips:
            anchor = key(c)
            if anchor is not None:
                last = anchor
            else:
                out[c.id] = last
        return out

    o_anchor = anchors(o_v1, lambda c: c.id if c.id in matches else None)
    r_anchor = anchors(r_v1, lambda c: m.original.id if (m := by_revised.get(c.id)) else None)
    slots_o: dict[str | None, list[PlanClip]] = {}
    for o in rejects:
        slots_o.setdefault(o_anchor.get(o.id), []).append(o)
    slots_r: dict[str | None, list[PlanClip]] = {}
    for r in adds:
        slots_r.setdefault(r_anchor.get(r.id), []).append(r)
    pairs: list[tuple[PlanClip, PlanClip]] = []
    for anchor, removed in slots_o.items():
        pairs += list(zip(removed, slots_r.get(anchor, []), strict=False))
    return pairs


def _finish(original: EditPlan, revised: EditPlan, entries: list[DiffEntry],
            warnings: Iterable[str] = ()) -> PlanDiff:
    counts = {k.value: sum(1 for e in entries if e.kind == k) for k in DiffKind}
    diff = PlanDiff(original_plan_id=original.id, revised_plan_id=revised.id,
                    original_program_seconds=round(original.program_duration, 3),
                    revised_program_seconds=round(revised.program_duration, 3),
                    entries=entries, counts=counts, warnings=list(warnings))
    diff.summary = render_summary(diff)
    return diff


def render_summary(diff: PlanDiff) -> str:
    c = diff.counts
    head = (f"{diff.original_plan_id} -> {diff.revised_plan_id or '(edited timeline)'}: "
            f"{c.get('keep', 0)} kept, {c.get('trim', 0)} trimmed, "
            f"{c.get('reorder', 0)} reordered, {c.get('replace', 0)} replaced, "
            f"{c.get('reject', 0)} removed, {c.get('add', 0)} added, "
            f"{c.get('transition', 0)} transition and {c.get('speed', 0)} speed change(s); "
            f"program {diff.original_program_seconds:.2f}s -> "
            f"{diff.revised_program_seconds:.2f}s")
    lines = [head]
    lines += [f"  {e.kind.value:<10} {e.track.value}  {e.detail}"
              for e in diff.entries if e.kind != DiffKind.KEEP]
    lines += [f"  warning: {w}" for w in diff.warnings]
    return "\n".join(lines)


# ---------------------------------------------------------------------- feedback


def events_from_diff(ws: Workspace, original: EditPlan, diff: PlanDiff, *, source: str,
                     explanation: str | None = None) -> list[FeedbackEvent]:
    """One feedback event per diff entry, shaped exactly like correction events."""
    project = ws.repo.get(Project, original.project_id)
    events = []
    for e in diff.entries:
        events.append(FeedbackEvent(
            id=new_id("fb"), edit_plan_id=original.id, revised_plan_id=diff.revised_plan_id,
            profile_id=original.planner.profile_id, event_type=FEEDBACK_TYPE[e.kind],
            clip_id=e.original_clip_id or e.revised_clip_id,
            original_decision=e.original, revised_decision=e.revised,
            context=event_context(original, project, e.original or e.revised) | {
                "diff_detail": e.detail, "matched_by": e.matched_by},
            explanation=explanation, source=source, created_at=utcnow(),
        ))
    return events


# ---------------------------------------------------------------------- NLE re-import


@dataclass
class ReimportResult:
    plan: EditPlan
    diff: PlanDiff
    events: list[FeedbackEvent]
    warnings: list[str]


_Key = tuple[TrackKind, int, float]


def _clip_hint(metadata: Any) -> tuple[str | None, str] | None:
    """(plan id, clip id) from our OTIO metadata or an ``ave_clip=plan/clip`` comment."""
    try:
        ours = metadata.get("ai_video_editor")
    except AttributeError:
        return None
    if ours is not None and "clip_id" in ours:
        plan_id = ours.get("plan_id")
        return (str(plan_id) if plan_id else None, str(ours["clip_id"]))

    def strings(value: Any) -> Iterable[str]:
        if isinstance(value, str):
            yield value
        elif hasattr(value, "items"):
            for v in value.values():
                yield from strings(v)
        elif isinstance(value, list | tuple) or type(value).__name__ == "AnyVector":
            for v in value:
                yield from strings(v)

    for text in strings(metadata):
        m = _COMMENT_HINT.search(text)
        if m:
            return m["plan"], m["clip"]
    return None


@dataclass
class _SideInfo:
    hints: dict[_Key, tuple[str | None, str]]
    offsets: dict[_Key, tuple[float, float]]
    dips: set[_Key]  # EDL dissolves our exporter wrote for a dip to black


def _side_info(path: Path, fmt: str, rate: float | None, sequence: str | None) -> _SideInfo:
    """Clip-id hints, transition in/out offsets and EDL dip markers, keyed like ``RawClip``.

    ``read_timeline`` flattens these away, so the top-level tracks are walked once more.
    """
    import opentimelineio as otio

    try:  # same NTSC handling as read_timeline, so the keys line up
        result, _, _ = load_otio(path, fmt, rate)
    except TimelineImportError:  # read_timeline already reported a usable error for this file
        return _SideInfo({}, {}, set())
    if isinstance(result, otio.schema.Timeline):
        timelines = [result]
    else:
        timelines = list(result.find_children(descended_from_type=otio.schema.Timeline))
    named = [t for t in timelines if sequence is None or t.name == sequence]
    if not named:
        return _SideInfo({}, {}, set())
    info = _SideInfo({}, {}, set())
    counters = {TrackKind.VIDEO: 0, TrackKind.AUDIO: 0}
    for track in named[0].tracks:
        kind = {otio.schema.TrackKind.Video: TrackKind.VIDEO,
                otio.schema.TrackKind.Audio: TrackKind.AUDIO}.get(track.kind)
        if kind is None:
            continue
        counters[kind] += 1
        pending: tuple[float, float] | None = None
        for item in track:
            if isinstance(item, otio.schema.Transition):
                pending = (item.in_offset.to_seconds(), item.out_offset.to_seconds())
                continue
            if isinstance(item, otio.schema.Clip):
                # Rounded twice exactly like RawClip.timeline_start then _key, or e.g.
                # 1.5015015 (36 frames at 23.976) keys as 1.501 here but 1.502 there.
                start = round(track.range_of_child(item).start_time.to_seconds(), 6)
                key = (kind, counters[kind], round(start, 3))
                hint = _clip_hint(item.metadata)
                if hint is not None:
                    info.hints[key] = hint
                if pending is not None:
                    info.offsets[key] = pending
                comments = (item.metadata.get("cmx_3600") or {}).get("comments") or []
                if any(str(text).upper().startswith(EDL_DIP_MARKER) for text in comments):
                    info.dips.add(key)
            pending = None
    return info


def _key(c: RawClip) -> _Key:
    return (c.track_kind, c.track_index, round(c.timeline_start, 3))


class _TimelineReader:
    def __init__(self, ws: Workspace, original: EditPlan, path: Path, rate: float | None,
                 sequence: str | None):
        self.ws = ws
        self.original = original
        fmt = detect_format(path)
        if fmt == "cmx_3600" and rate is None:
            rate = original.output.fps
        self.raw = read_timeline(path, rate=rate, sequence=sequence)
        side = _side_info(path, fmt, rate, sequence)
        self.side_hints, self.offsets, self.dips = side.hints, side.offsets, side.dips
        self.prefer_name = fmt == "cmx_3600"
        project = ws.repo.get(Project, original.project_id)
        self.assets = {a.id: a for a in ws.assets(project.id)}
        self.index = MediaIndex(list(self.assets.values()))
        self.frame = 1.0 / (self.raw.frame_rate or original.output.fps)
        self.warnings = list(self.raw.warnings)
        self.ids = (f"t{n:04d}" for n in range(1, 1_000_000))
        self.hints: dict[str, str] = {}  # draft clip id -> original clip id

    def _label(self, c: RawClip) -> str:
        what = "V1" if c.track_index == 1 else f"V{c.track_index}"
        if c.track_kind == TrackKind.AUDIO:
            what = f"A{c.track_index}"
        name = c.name or basename_of(c.target_url) or "?"
        return f"{what} clip {name!r} at {c.timeline_start:.2f}s"

    def map(self, c: RawClip) -> Mapping | None:
        if c.generator_kind:
            self.warnings.append(f"{self._label(c)} is a generator ({c.generator_kind}); "
                                 "not representable in the plan, left out")
            return None
        m = self.index.resolve(c, prefer_name=self.prefer_name)
        if m.asset is None:
            self.warnings.append(f"unmapped {self._label(c)} left out of the revised plan: "
                                 + "; ".join(m.notes or [m.method]))
            return None
        if m.confidence < MIN_CONFIDENCE:
            self.warnings.append(f"low-confidence mapping for {self._label(c)} -> "
                                 f"{m.asset.filename}: " + "; ".join(m.notes or [m.method]))
        return m

    def _new_clip(self, c: RawClip, m: Mapping, track: Track, *, extra_in: float = 0.0,
                  transition: PlanTransition | None = None) -> PlanClip:
        assert m.asset is not None
        clip = PlanClip(
            id=next(self.ids), track=track, media_asset_id=m.asset.id,
            source_start_seconds=round(m.source_start - extra_in * c.speed, 4),
            source_end_seconds=round(m.source_start + c.source_duration, 4),
            timeline_start_seconds=round(max(0.0, c.timeline_start - extra_in), 4),
            speed=c.speed, transition_in=transition or PlanTransition(),
            use_source_audio=track != Track.V2, rationale="from the edited timeline")
        hint = self.side_hints.get(_key(c))
        if hint is not None and hint[0] in (None, self.original.id):
            self.hints[clip.id] = hint[1]
        return clip

    def build(self) -> EditPlan:
        clips = self.raw.clips
        video = [c for c in clips if c.track_kind == TrackKind.VIDEO]
        audio = [c for c in clips if c.track_kind == TrackKind.AUDIO]
        v1 = self._primary(sorted((c for c in video if c.track_index == 1),
                                  key=lambda c: c.timeline_start))
        overlays = [(c, m) for c in sorted((c for c in video if c.track_index > 1),
                                           key=lambda c: (c.timeline_start, c.track_index))
                    if (m := self.map(c)) is not None]
        v2 = self._placed(overlays, Track.V2)
        music_raw: list[tuple[RawClip, Mapping]] = []
        sound_raw: list[tuple[RawClip, MediaAsset]] = []
        for c in audio:
            m = self.map(c)
            if m is None or m.asset is None:
                continue
            if m.asset.role == MediaRole.MUSIC or c.track_index > 1:
                music_raw.append((c, m))
            else:
                sound_raw.append((c, m.asset))
        if self.raw.audio_tracks == 0:
            m1 = [c.model_copy(deep=True) for c in self.original.track_clips(Track.M1)]
            for kept in m1:
                self.hints[kept.id] = kept.id
            if m1:
                self.warnings.append("the edited timeline has no audio tracks; music kept "
                                     "from the original plan")
        else:
            m1 = self._placed(sorted(music_raw, key=lambda cm: (cm[0].timeline_start,
                                                                 cm[0].track_index)), Track.M1)
            for clip, raw_clip in v1:
                clip.use_source_audio = self._has_sound(clip, raw_clip, sound_raw)
        plan = self.original.model_copy(deep=True)
        plan.clips = [c for c, _ in v1] + v2 + m1
        wanted = {c.id: c.transition_in.duration_seconds for c, _ in v1
                  if c.transition_in.type == "crossfade"}
        self.warnings += relayout(plan, [c for c, _ in v1])
        self.warnings += _keep_dissolves(plan, wanted)
        return plan

    def _primary(self, raws: list[RawClip]) -> list[tuple[PlanClip, RawClip]]:
        out: list[tuple[PlanClip, RawClip]] = []
        prev_raw: RawClip | None = None
        prev_mapped = False
        for c in raws:
            if prev_raw is not None and c.timeline_start - prev_raw.timeline_end > 1.5 * self.frame:
                self.warnings.append(f"{c.timeline_start - prev_raw.timeline_end:.2f}s gap on V1 "
                                     f"before {c.timeline_start:.2f}s closed (V1 is gapless)")
            m = self.map(c)
            prev_raw, was_mapped, prev_mapped = c, prev_mapped, m is not None
            if m is None:
                continue
            trans, extra_in = PlanTransition(), 0.0
            t = c.transition_in
            if t is not None and t.type == TransitionType.FADE_IN:
                self.warnings.append("fade-in at the start of V1 not imported; use output fades")
            elif t is not None and out and was_mapped:
                if _key(c) in self.dips and t.duration_seconds >= MIN_TRANSITION:
                    # A dip our EDL writer had to label a dissolve: no overlap to restore.
                    trans = PlanTransition(type="dip_to_black",
                                           duration_seconds=round(t.duration_seconds, 4))
                elif t.type in (TransitionType.CROSSFADE, TransitionType.OTHER):
                    if t.type == TransitionType.OTHER:
                        self.warnings.append(f"transition {t.raw_name!r} at "
                                             f"{c.timeline_start:.2f}s imported as a crossfade")
                    half = t.duration_seconds / 2
                    extra_in, extra_out = self.offsets.get(_key(c), (half, half))
                    d = extra_in + extra_out
                    if d >= MIN_TRANSITION:
                        trans = PlanTransition(type="crossfade", duration_seconds=round(d, 4))
                        prev = out[-1][0]
                        # Restore the outgoing clip's handle consumed by the transition.
                        prev.source_end_seconds = round(
                            prev.source_end_seconds + extra_out * prev.speed, 4)
                    else:
                        extra_in = 0.0
                elif t.type == TransitionType.DIP_TO_BLACK and t.duration_seconds >= MIN_TRANSITION:
                    trans = PlanTransition(type="dip_to_black",
                                           duration_seconds=round(t.duration_seconds, 4))
            elif t is not None and t.type not in (TransitionType.CUT, TransitionType.FADE_OUT):
                self.warnings.append(f"transition at {c.timeline_start:.2f}s dropped: the "
                                     "clip before it is not in the revised plan")
            out.append((self._new_clip(c, m, Track.V1, extra_in=extra_in, transition=trans), c))
        return out

    def _placed(self, items: list[tuple[RawClip, Mapping]], track: Track) -> list[PlanClip]:
        out: list[PlanClip] = []
        for c, m in items:
            if c.transition_in is not None and c.transition_in.type not in (
                    TransitionType.CUT, TransitionType.FADE_IN, TransitionType.FADE_OUT):
                self.warnings.append(f"{self._label(c)}: transitions are only supported on "
                                     "V1; imported as a cut")
            clip = self._new_clip(c, m, track)
            if out and clip.timeline_start_seconds < out[-1].timeline_end_seconds - 1e-3:
                self.warnings.append(f"{self._label(c)} overlaps {out[-1].id} on "
                                     f"{track.value}; left out (one {track.value} layer)")
                self.hints.pop(clip.id, None)
                continue
            out.append(clip)
        return out

    def _has_sound(self, clip: PlanClip, raw: RawClip,
                   sound: list[tuple[RawClip, MediaAsset]]) -> bool:
        need = 0.5 * (raw.timeline_end - raw.timeline_start)
        for a, asset in sound:
            if asset.id != clip.media_asset_id:
                continue
            overlap = min(a.timeline_end, raw.timeline_end) - max(a.timeline_start,
                                                                    raw.timeline_start)
            if overlap >= need:
                return True
        return False


def _keep_dissolves(plan: EditPlan, wanted: dict[str, float]) -> list[str]:
    """Undo ``relayout``'s planner clamp (0.45 x clip) on dissolves the editor made.

    The handles restored for an NLE dissolve make ``d`` the overlap that reproduces the
    editor's cut points; clamping ``d`` without trimming the handles would push every later
    clip late. Any dissolve shorter than both clips is valid (validation's limit), so keep
    it and ripple V1 again; V2/M1 are then kept inside the (shorter) program.
    """
    v1 = plan.track_clips(Track.V1)
    changed = False
    for prev, clip in itertools.pairwise(v1):
        d = wanted.get(clip.id)
        trans = clip.transition_in
        if (d is not None and trans.type == "crossfade" and trans.duration_seconds < d - 1e-6
                and d < min(prev.timeline_duration, clip.timeline_duration) - 1e-3):
            clip.transition_in = PlanTransition(type="crossfade", duration_seconds=round(d, 4))
            changed = True
    if not changed:
        return []
    t = 0.0
    for i, clip in enumerate(v1):
        overlap = clip.transition_in.duration_seconds if (
            i and clip.transition_in.type == "crossfade") else 0.0
        clip.timeline_start_seconds = round(t - overlap, 4)
        t = clip.timeline_start_seconds + clip.timeline_duration
    kept: list[PlanClip] = []
    warnings: list[str] = []
    for clip in plan.clips:
        if clip.track != Track.V1 and clip.timeline_start_seconds >= t - 0.25:
            warnings.append(f"{clip.id} removed: it started after the new program end")
            continue  # relayout's rule: nothing may start in the last 0.25 s
        if clip.track != Track.V1 and clip.timeline_end_seconds > t + 1e-6:
            warnings.append(f"{clip.id} shortened to end with the program")
            clip.source_end_seconds = round(
                clip.source_start_seconds + (t - clip.timeline_start_seconds) * clip.speed, 4)
            clip.fade_out_seconds = min(clip.fade_out_seconds, clip.timeline_duration)
        kept.append(clip)
    plan.clips = kept
    return warnings


def _enrich(ws: Workspace, original: EditPlan, draft: EditPlan, diff: PlanDiff) -> None:
    """Carry ids and provenance of matched clips over; give new clips ``r###`` ids."""
    by_id = {c.id: c for c in original.clips}
    rename: dict[str, str] = {}
    for e in diff.entries:
        if e.kind in (DiffKind.REJECT, DiffKind.ADD, DiffKind.REPLACE):
            continue
        if e.revised_clip_id and e.original_clip_id:
            rename[e.revised_clip_id] = e.original_clip_id
    new_ids = first_free_ids({c.id for c in original.clips})
    shots: dict[str, list[Shot]] = {}
    for clip in draft.clips:
        source = by_id.get(rename.get(clip.id, ""))
        if source is not None:
            clip.id = source.id
            clip.candidate_id, clip.shot_id = source.candidate_id, source.shot_id
            clip.rationale, clip.evidence_refs = source.rationale, list(source.evidence_refs)
            clip.score, clip.gain_db = source.score, source.gain_db
            clip.fade_in_seconds = min(source.fade_in_seconds, clip.timeline_duration)
            clip.fade_out_seconds = min(source.fade_out_seconds, clip.timeline_duration)
            continue
        clip.id = next(new_ids)
        clip.rationale = "added in the editor"
        if clip.media_asset_id not in shots:
            shots[clip.media_asset_id] = ws.repo.list(Shot, media_asset_id=clip.media_asset_id)
        shot = _best_shot(shots[clip.media_asset_id], clip.source_start_seconds,
                          clip.source_end_seconds)
        clip.shot_id = shot.id if shot else None


@dataclass
class TimelineRevision:
    plan: EditPlan  # unsaved and not yet validated
    warnings: list[str]
    fps: float  # the edited timeline's frame rate (diff tolerances are one frame)
    # original clip id -> how its timeline clip was matched ("clip_id" metadata or overlap)
    matched_by: dict[str, tuple[Literal["clip_id", "overlap"], float | None]]


def plan_from_timeline(ws: Workspace, original: EditPlan, path: Path, *,
                       rate: float | None = None, sequence: str | None = None
                       ) -> TimelineRevision:
    """Build a revision of ``original`` from an edited timeline (not saved or validated)."""
    reader = _TimelineReader(ws, original, path, rate, sequence)
    draft = reader.build()
    first = diff_plans(original, draft, hints=reader.hints, use_clip_ids=False,
                       fps=1.0 / reader.frame)
    _enrich(ws, original, draft, first)
    if reader.raw.audio_tracks == 0:
        # Without audio tracks (EDL) source sound follows the matched original clip.
        for clip in draft.track_clips(Track.V1):
            source = original.clip(clip.id)
            clip.use_source_audio = source.use_source_audio if source else True
    how = {e.original_clip_id: (e.matched_by, e.iou) for e in first.entries
           if e.original_clip_id and e.matched_by is not None}
    return TimelineRevision(draft, reader.warnings, 1.0 / reader.frame, how)


def import_edited_timeline(ws: Workspace, original: EditPlan, path: Path, *,
                           rate: float | None = None, sequence: str | None = None,
                           explanation: str | None = None, persist: bool = True
                           ) -> ReimportResult:
    """Turn an NLE-edited export of ``original`` into a revision plus feedback events."""
    built = plan_from_timeline(ws, original, path, rate=rate, sequence=sequence)
    revised, warnings = built.plan, built.warnings
    if not revised.track_clips(Track.V1):
        raise TimelineImportError(
            "the edited timeline has no mappable clips on its first video track"
            + ("; " + "; ".join(warnings) if warnings else ""))
    finalize_revision(ws, original, revised, planner="nle_reimport",
                      note=f"re-imported from edited timeline {path.name} "
                           f"(revision of {original.id})", warnings=warnings)
    diff = diff_plans(original, revised, fps=built.fps)
    for e in diff.entries:  # report how the *timeline* clip was matched, not the renamed id
        if e.original_clip_id in built.matched_by:
            e.matched_by, e.iou = built.matched_by[e.original_clip_id]
    diff.warnings = list(warnings)
    diff.summary = render_summary(diff)
    events = events_from_diff(ws, original, diff, source="nle_reimport", explanation=explanation)
    if persist:
        # Re-importing the same edit must not count the same feedback twice.
        previous = identical_revision(ws, original, revised, events, planner="nle_reimport")
        if previous is not None:
            prior, prior_events = previous
            diff.revised_plan_id = prior.id  # the unsaved duplicate's id would name nothing
            diff.summary = render_summary(diff)
            return ReimportResult(prior, diff, prior_events, [
                *warnings, f"{ALREADY_APPLIED} {prior.id}; nothing new was recorded"])
        persist_revision(ws, revised, events)
    return ReimportResult(revised, diff, events, warnings)
