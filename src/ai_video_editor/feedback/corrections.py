"""Corrections: explicit, replayable edits to a plan that are recorded as feedback.

A corrections file (or CLI flags) lists operations. Applying them to a plan produces a
new plan revision (the original is kept) plus one ``FeedbackEvent`` per operation and
feedback examples for retrieval. Applying the same file to the same plan always gives
the same result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_video_editor.domain.common import Provenance, new_id, utcnow
from ai_video_editor.domain.models import EditExample, FeedbackEvent, FeedbackType, Project
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlannerInfo, PlanTransition, Track
from ai_video_editor.errors import EditorError, PlanValidationError
from ai_video_editor.planning.service import plan_profile, save_plan
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.retrieval.candidates import CandidatePool
from ai_video_editor.style.features import ProjectNorms, shot_features
from ai_video_editor.workspace import Workspace


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")
    note: str | None = None


class KeepOp(_Op):
    op: Literal["keep"]
    clip_id: str


class RejectOp(_Op):
    op: Literal["reject"]
    clip_id: str


class TrimOp(_Op):
    op: Literal["trim"]
    clip_id: str
    source_start: float | None = None
    source_end: float | None = None


class MoveOp(_Op):
    op: Literal["move"]
    clip_id: str
    to_index: int = Field(ge=0, description="New 0-based position among V1 clips.")


class ReplaceOp(_Op):
    op: Literal["replace"]
    clip_id: str
    candidate_id: str | None = None
    asset_id: str | None = None
    source_start: float | None = None
    source_end: float | None = None


class TransitionOp(_Op):
    op: Literal["transition"]
    clip_id: str
    type: Literal["cut", "crossfade", "dip_to_black"]
    duration: float = 0.5


class SpeedOp(_Op):
    op: Literal["speed"]
    clip_id: str
    speed: float = Field(gt=0)


class AddOp(_Op):
    op: Literal["add"]
    track: Literal["V1", "V2"] = "V2"
    candidate_id: str | None = None
    asset_id: str | None = None
    source_start: float | None = None
    source_end: float | None = None
    at_index: int | None = None  # V1 position
    at_seconds: float | None = None  # V2 program time


class ApproveOp(_Op):
    op: Literal["approve"]


Operation = Annotated[
    KeepOp | RejectOp | TrimOp | MoveOp | ReplaceOp | TransitionOp | SpeedOp | AddOp
    | ApproveOp,
    Field(discriminator="op"),
]


class CorrectionSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    operations: list[Operation]
    explanation: str | None = None

    @classmethod
    def load(cls, path: Path) -> CorrectionSet:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))


EVENT_TYPE = {
    "keep": FeedbackType.KEEP, "reject": FeedbackType.REJECT, "trim": FeedbackType.TRIM,
    "move": FeedbackType.REORDER, "replace": FeedbackType.REPLACE,
    "transition": FeedbackType.TRANSITION, "speed": FeedbackType.SPEED, "add": FeedbackType.ADD,
    "approve": FeedbackType.APPROVE,
}


def relayout(plan: EditPlan, v1_order: list[PlanClip]) -> list[str]:
    """Recompute V1 positions in the given order; keep V2/M1 inside the program."""
    warnings: list[str] = []
    t = 0.0
    prev: PlanClip | None = None
    for i, clip in enumerate(v1_order):
        if i == 0 and clip.transition_in.type != "cut":
            clip.transition_in = PlanTransition()
        start = t
        if prev is not None and clip.transition_in.type == "crossfade":
            d = min(clip.transition_in.duration_seconds, 0.45 * clip.timeline_duration,
                    0.45 * prev.timeline_duration)
            clip.transition_in = PlanTransition(type="crossfade", duration_seconds=round(d, 3))
            start = t - d
        clip.timeline_start_seconds = round(start, 4)
        t = start + clip.timeline_duration
        prev = clip
    program = t
    others = [c for c in plan.clips if c.track != Track.V1]
    kept: list[PlanClip] = []
    for clip in others:
        if clip.timeline_start_seconds >= program - 0.25:
            warnings.append(f"{clip.id} removed: it started after the new program end")
            continue
        if clip.timeline_end_seconds > program:
            clip.source_end_seconds = round(
                clip.source_start_seconds + (program - clip.timeline_start_seconds) * clip.speed, 4)
        kept.append(clip)
    plan.clips = [*v1_order, *kept]
    return warnings


class _Applier:
    def __init__(self, ws: Workspace, plan: EditPlan, source: str):
        self.ws = ws
        self.original = plan
        self.plan = plan.model_copy(deep=True)
        self.source = source
        self.project = ws.repo.get(Project, plan.project_id)
        self._pool: CandidatePool | None = None
        self.events: list[FeedbackEvent] = []
        self.warnings: list[str] = []
        self._added = 0
        # Explicit V1 order: positions are recomputed once, after all operations.
        self.v1_order = [c.id for c in self.plan.track_clips(Track.V1)]

    @property
    def pool(self) -> CandidatePool:
        if self._pool is None:
            self._pool = CandidatePool(self.ws, self.project)
        return self._pool

    def clip(self, clip_id: str | None) -> PlanClip:
        found = self.plan.clip(clip_id) if clip_id else None
        if found is None:
            raise EditorError(f"plan {self.original.id} has no clip '{clip_id}'")
        return found

    def _resolve_source(self, candidate_id: str | None, asset_id: str | None,
                        start: float | None, end: float | None) -> tuple[str, str | None, float,
                                                                         float, str | None]:
        if candidate_id:
            cand = self.pool.by_id.get(candidate_id)
            if cand is None:
                raise EditorError(f"unknown candidate '{candidate_id}' (see 'ave search')")
            return (cand.media_asset_id, cand.shot_id, start if start is not None
                    else cand.source_start, end if end is not None else cand.source_end, cand.id)
        if asset_id and start is not None and end is not None:
            return asset_id, None, start, end, None
        raise EditorError("give candidate_id, or asset_id with source_start and source_end")

    def _new_clip_id(self) -> str:
        self._added += 1
        return f"r{self._added:03d}"

    def apply(self, op: Any) -> None:
        name = op.op
        before: dict[str, Any] | None = None
        after: dict[str, Any] | None = None
        clip_id = getattr(op, "clip_id", None)
        if clip_id:
            before = self.clip(clip_id).model_dump(mode="json")
        if name in ("keep", "approve"):
            after = before
        elif name == "reject":
            self.plan.clips = [c for c in self.plan.clips if c.id != clip_id]
            self.v1_order = [i for i in self.v1_order if i != clip_id]
        elif name == "trim":
            c = self.clip(clip_id)
            if op.source_start is not None:
                c.source_start_seconds = op.source_start
            if op.source_end is not None:
                c.source_end_seconds = op.source_end
            after = c.model_dump(mode="json")
        elif name == "move":
            c = self.clip(clip_id)
            if c.track != Track.V1:
                raise EditorError("only V1 clips can be reordered; trim V2 positions instead")
            self.v1_order.remove(c.id)
            self.v1_order.insert(min(op.to_index, len(self.v1_order)), c.id)
            after = c.model_dump(mode="json") | {"order_index": op.to_index}
        elif name == "replace":
            c = self.clip(clip_id)
            asset_id, shot_id, s, e, cand = self._resolve_source(
                op.candidate_id, op.asset_id, op.source_start, op.source_end)
            if op.source_end is None and cand is not None and c.track != Track.M1:
                e = min(e, s + c.timeline_duration * c.speed)  # keep the slot length
            c.media_asset_id, c.shot_id, c.candidate_id = asset_id, shot_id, cand
            c.source_start_seconds, c.source_end_seconds = round(s, 4), round(e, 4)
            c.rationale = f"replaced by user{': ' + op.note if op.note else ''}"
            after = c.model_dump(mode="json")
        elif name == "transition":
            c = self.clip(clip_id)
            c.transition_in = PlanTransition(
                type=op.type, duration_seconds=0.0 if op.type == "cut" else op.duration)
            after = c.model_dump(mode="json")
        elif name == "speed":
            c = self.clip(clip_id)
            c.speed = op.speed
            after = c.model_dump(mode="json")
        elif name == "add":
            asset_id, shot_id, s, e, cand = self._resolve_source(
                op.candidate_id, op.asset_id, op.source_start, op.source_end)
            new = PlanClip(id=self._new_clip_id(), track=Track(op.track), media_asset_id=asset_id,
                           shot_id=shot_id, candidate_id=cand, source_start_seconds=round(s, 4),
                           source_end_seconds=round(e, 4),
                           timeline_start_seconds=op.at_seconds or 0.0,
                           use_source_audio=op.track == "V1",
                           rationale=f"added by user{': ' + op.note if op.note else ''}")
            if op.track == "V1":
                index = op.at_index if op.at_index is not None else len(self.v1_order)
                self.v1_order.insert(min(index, len(self.v1_order)), new.id)
            elif op.at_seconds is None:
                raise EditorError("adding a V2 cutaway needs at_seconds")
            self.plan.clips.append(new)
            clip_id = new.id
            after = new.model_dump(mode="json")
        self.events.append(self._event(name, clip_id, before, after, op.note))

    def _event(self, name: str, clip_id: str | None, before: dict[str, Any] | None,
               after: dict[str, Any] | None, note: str | None) -> FeedbackEvent:
        program = max(self.original.program_duration, 1e-6)
        ref = before or after or {}
        context: dict[str, Any] = {"driver": self.original.driver.value,
                                   "ordering": self.original.ordering.value,
                                   "content_tags": self.project.content_tags}
        if ref:
            context |= {"track": ref.get("track"), "candidate_id": ref.get("candidate_id"),
                        "position_norm": round(ref.get("timeline_start_seconds", 0) / program, 4)}
        return FeedbackEvent(
            id=new_id("fb"), edit_plan_id=self.original.id,
            profile_id=self.original.planner.profile_id, event_type=EVENT_TYPE[name],
            clip_id=clip_id, original_decision=before, revised_decision=after,
            context=context, explanation=note, source=self.source, created_at=utcnow(),
        )


def apply_corrections(ws: Workspace, plan: EditPlan, operations: list[Any], *,
                      source: str = "cli", explanation: str | None = None,
                      persist: bool = True) -> tuple[EditPlan, list[FeedbackEvent], list[str]]:
    applier = _Applier(ws, plan, source)
    for op in operations:
        applier.apply(op)
    revised = applier.plan
    by_id = {c.id: c for c in revised.clips}
    warnings = relayout(revised, [by_id[i] for i in applier.v1_order])
    revised.id = new_id("plan")
    revised.parent_plan_id = plan.id
    revised.created_at = utcnow()
    revised.planner = PlannerInfo(
        name="revision", version="1", profile_id=plan.planner.profile_id,
        profile_version=plan.planner.profile_version, conditions=plan.planner.conditions)
    revised.target_duration_seconds = round(max(revised.program_duration, 0.1), 3)
    revised.notes = [*plan.notes, f"revision of {plan.id}: {len(operations)} correction(s)"
                     + (f" — {explanation}" if explanation else "")]
    revised.warnings = warnings
    for event in applier.events:
        event.revised_plan_id = revised.id
    report = validate_plan(ws, revised, profile=plan_profile(ws, plan))
    if not report.ok:
        raise PlanValidationError("the corrected plan is invalid", report.errors)
    if persist:
        with ws.repo.transaction():
            save_plan(ws, revised)
            ws.repo.save_many(applier.events)
            ws.repo.save_many(feedback_examples(ws, applier.events))
    return revised, applier.events, warnings


def feedback_examples(ws: Workspace, events: list[FeedbackEvent]) -> list[EditExample]:
    """Kept/added/replacement clips become positive examples, rejected ones negative."""
    from ai_video_editor.domain.models import Shot

    out: list[EditExample] = []
    shots_cache: dict[str, list[Shot]] = {}
    for event in events:
        pairs: list[tuple[dict[str, Any] | None, bool]] = []
        if event.event_type in (FeedbackType.KEEP, FeedbackType.ADD, FeedbackType.TRIM):
            pairs.append((event.revised_decision, True))
        elif event.event_type == FeedbackType.REJECT:
            pairs.append((event.original_decision, False))
        elif event.event_type == FeedbackType.REPLACE:
            pairs += [(event.original_decision, False), (event.revised_decision, True)]
        for decision, selected in pairs:
            if not decision:
                continue
            asset_id = decision["media_asset_id"]
            if asset_id not in shots_cache:
                shots_cache[asset_id] = ws.repo.list(Shot, media_asset_id=asset_id)
            shots = shots_cache[asset_id]
            start, end = decision["source_start_seconds"], decision["source_end_seconds"]
            shot = max(shots, default=None, key=lambda s: min(end, s.source_end_seconds)
                       - max(start, s.source_start_seconds))
            norms = ProjectNorms.from_shots(shots)
            out.append(EditExample(
                id=new_id("ex"), feedback_event_id=event.id, media_asset_id=asset_id,
                shot_id=shot.id if shot else None, selected=selected,
                category="overlay" if decision.get("track") == "V2" else
                ("speech" if shot and (shot.speech_ratio or 0) >= 0.5 else "visual"),
                track=decision.get("track", "V1"),
                position_norm=event.context.get("position_norm"),
                timeline_duration_seconds=(end - start) / decision.get("speed", 1.0),
                source_duration_seconds=end - start,
                features=shot_features(shot, norms) if shot else {},
                text=(shot.transcript_text or "") if shot else "",
                content_tags=list(event.context.get("content_tags", [])),
                provenance=Provenance.FEEDBACK,
            ))
    return out


def parse_cli_ops(reject: tuple[str, ...], keep: tuple[str, ...], trim: tuple[str, ...],
                  move: tuple[str, ...], replace: tuple[str, ...], transition: tuple[str, ...],
                  speed: tuple[str, ...], note: str | None) -> list[Any]:
    """Turn ``ave plan edit`` flags (``c003:1.2:3.4`` style) into operations."""
    ops: list[Any] = []

    def parts(value: str, n: int, what: str) -> list[str]:
        items = value.split(":")
        if len(items) < n:
            raise EditorError(f"--{what} expects {n} ':'-separated values, got '{value}'")
        return items

    for v in keep:
        ops.append(KeepOp(op="keep", clip_id=v, note=note))
    for v in reject:
        ops.append(RejectOp(op="reject", clip_id=v, note=note))
    for v in trim:
        cid, a, b = parts(v, 3, "trim")[:3]
        ops.append(TrimOp(op="trim", clip_id=cid, source_start=float(a) if a else None,
                          source_end=float(b) if b else None, note=note))
    for v in replace:
        cid, cand = parts(v, 2, "replace")[:2]
        ops.append(ReplaceOp(op="replace", clip_id=cid, candidate_id=cand, note=note))
    for v in transition:
        items = parts(v, 2, "transition")
        ops.append(TransitionOp(op="transition", clip_id=items[0], type=items[1],  # type: ignore[arg-type]
                                duration=float(items[2]) if len(items) > 2 else 0.5, note=note))
    for v in speed:
        cid, s = parts(v, 2, "speed")[:2]
        ops.append(SpeedOp(op="speed", clip_id=cid, speed=float(s), note=note))
    for v in move:
        cid, idx = parts(v, 2, "move")[:2]
        ops.append(MoveOp(op="move", clip_id=cid, to_index=int(idx), note=note))
    return ops
