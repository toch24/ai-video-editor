"""Historical edit examples: real decisions (and known non-selections) with context.

Examples are evidence for retrieval ("the creator used shots like this, in this kind of
position, for about this long"), never rules. Non-selected shots become negative
examples only for projects marked ``footage_complete``; otherwise we cannot know whether
a clip was rejected or simply never part of that edit's footage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_video_editor.domain.common import Provenance, new_id
from ai_video_editor.domain.models import (
    EditDecision,
    EditExample,
    MediaRole,
    Shot,
    TrackKind,
)
from ai_video_editor.style.features import ProjectNorms, shot_features
from ai_video_editor.style.statistics import (
    BEAT_TOLERANCE,
    TimelineContext,
    music_beats_on_timeline,
    section_of,
)
from ai_video_editor.workspace import Workspace


def best_shot(shots: list[Shot], start: float, end: float) -> Shot | None:
    best, best_overlap = None, 0.0
    for shot in shots:
        overlap = min(end, shot.source_end_seconds) - max(start, shot.source_start_seconds)
        if overlap > best_overlap:
            best, best_overlap = shot, overlap
    return best


def _category(ctx: TimelineContext, d: EditDecision) -> str:
    if d.track_kind == TrackKind.VIDEO and d.track_index >= 2:
        return "overlay"
    speech = ctx.speech_seconds(d)
    if speech is not None and speech >= 0.5 * d.timeline_duration:
        return "speech"
    return "visual"


def _speech_aligned(ctx: TimelineContext, d: EditDecision) -> bool | None:
    asset = ctx.mapped(d)
    tr = ctx.transcripts.get(asset.id) if asset else None
    if tr is None:
        return None

    def inside_speech(t: float) -> bool:
        return any(s.start + 0.05 < t < s.end - 0.05 for s in tr.segments)

    return not inside_speech(d.source_start_seconds) and not inside_speech(d.source_end_seconds)


def _text(ctx: TimelineContext, d: EditDecision, shot: Shot | None) -> str:
    parts: list[str] = []
    asset = ctx.mapped(d)
    if asset is not None:
        parts.append(Path(asset.filename).stem.replace("_", " ").replace("-", " "))
        tr = ctx.transcripts.get(asset.id)
        if tr is not None:
            parts.append(tr.text_between(d.source_start_seconds, d.source_end_seconds))
    if shot is not None:
        parts += [shot.visual_description or "", " ".join(shot.tags)]
    return " ".join(p for p in parts if p).strip()


def build_examples(ctx: TimelineContext) -> list[EditExample]:
    """Examples for one reference timeline. Rendered-only references yield none."""
    if ctx.timeline.provenance != Provenance.TIMELINE:
        return []
    project_shots = [s for shots in ctx.shots.values() for s in shots]
    norms = ProjectNorms.from_shots(project_shots)
    p = ctx.program_duration
    beats, covered = music_beats_on_timeline(ctx)
    beat_arr = np.asarray(beats) if beats else None

    used = [d for d in ctx.decisions if d.track_kind == TrackKind.VIDEO
            and ctx.mapped(d) is not None]
    v1 = ctx.v1
    cats = {d.id: _category(ctx, d) for d in used}
    examples: list[EditExample] = []
    for d in used:
        asset = ctx.mapped(d)
        assert asset is not None
        shot = best_shot(ctx.shots.get(asset.id, []), d.source_start_seconds,
                         d.source_end_seconds)
        speech = ctx.speech_seconds(d)
        features = shot_features(
            shot, norms, duration=shot.duration_seconds if shot else d.source_duration,
            speech_ratio=None if speech is None else min(1.0, speech / d.timeline_duration),
        )
        prev_cat = next_cat = None
        if d.track_index == 1 and d in v1:
            i = v1.index(d)
            prev_cat = cats.get(v1[i - 1].id) if i > 0 else None
            next_cat = cats.get(v1[i + 1].id) if i + 1 < len(v1) else None
        on_beat = None
        if beat_arr is not None and any(a <= d.timeline_start_seconds <= b for a, b in covered):
            on_beat = bool(np.min(np.abs(beat_arr - d.timeline_start_seconds)) <= BEAT_TOLERANCE)
        position = d.timeline_start_seconds / p if p > 0 else None
        examples.append(EditExample(
            id=new_id("ex"),
            reference_timeline_id=ctx.timeline.id,
            edit_decision_id=d.id,
            media_asset_id=asset.id,
            shot_id=shot.id if shot else None,
            selected=True,
            category=cats[d.id],
            track=f"V{d.track_index}",
            position_norm=position,
            section=section_of((d.timeline_start_seconds + d.timeline_end_seconds) / 2 / p)
            if p > 0 else None,
            timeline_duration_seconds=d.timeline_duration,
            source_duration_seconds=d.source_duration,
            in_offset_norm=(
                (d.source_start_seconds - shot.source_start_seconds) / shot.duration_seconds
                if shot and shot.duration_seconds > 0 else None
            ),
            previous_category=prev_cat,
            next_category=next_cat,
            cut_on_beat=on_beat,
            speech_aligned=_speech_aligned(ctx, d),
            transition_in=d.transition_in.type.value if d.transition_in else "cut",
            features=features,
            text=_text(ctx, d, shot),
            content_tags=list(ctx.project.content_tags),
            mapping_confidence=d.mapping_confidence,
            provenance=Provenance.TIMELINE,
        ))

    if ctx.project.footage_complete:
        examples += _negatives(ctx, used, norms)
    return examples


def _negatives(ctx: TimelineContext, used: list[EditDecision], norms: ProjectNorms
               ) -> list[EditExample]:
    ranges: dict[str, list[tuple[float, float]]] = {}
    for d in used:
        if d.media_asset_id:
            ranges.setdefault(d.media_asset_id, []).append(
                (d.source_start_seconds, d.source_end_seconds))
    out: list[EditExample] = []
    for asset_id, shots in ctx.shots.items():
        asset = ctx.assets.get(asset_id)
        if asset is None or asset.role != MediaRole.FOOTAGE:
            continue
        for shot in shots:
            hit = any(min(b, shot.source_end_seconds) - max(a, shot.source_start_seconds) > 0
                      for a, b in ranges.get(asset_id, []))
            if hit:
                continue
            out.append(EditExample(
                id=new_id("ex"),
                reference_timeline_id=ctx.timeline.id,
                media_asset_id=asset_id,
                shot_id=shot.id,
                selected=False,
                category="speech" if (shot.speech_ratio or 0) >= 0.5 else "visual",
                features=shot_features(shot, norms),
                text=" ".join(p for p in [Path(asset.filename).stem, shot.transcript_text or "",
                                          shot.visual_description or ""] if p),
                content_tags=list(ctx.project.content_tags),
                provenance=Provenance.TIMELINE,
            ))
    return out


def rebuild_examples(ws: Workspace, ctxs: list[TimelineContext]) -> int:
    """Replace stored examples for these timelines. Feedback examples are untouched."""
    total = 0
    with ws.repo.transaction():
        for ctx in ctxs:
            ws.repo.delete_where(EditExample, reference_timeline_id=ctx.timeline.id)
            examples = build_examples(ctx)
            ws.repo.save_many(examples)
            total += len(examples)
    return total

