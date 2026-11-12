"""Corrections: explicit, replayable edits to a plan that are recorded as feedback.

A corrections file (or CLI flags) lists operations. Applying them to a plan produces a
new plan revision (the original is kept) plus one ``FeedbackEvent`` per operation and
feedback examples for retrieval. Applying the same file to the same plan always gives
the same clips and timings: operations run in file order, V1 is re-laid out once at the
end, and clips added by the user get the first free ids ``r001``, ``r002``...
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_video_editor.domain.common import Provenance, new_id, utcnow
from ai_video_editor.domain.models import (
    EditExample,
    FeedbackEvent,
    FeedbackType,
    Project,
    Shot,
)
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlannerInfo, PlanTransition, Track
from ai_video_editor.errors import EditorError, PlanValidationError
from ai_video_editor.planning.service import plan_profile, save_plan
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.retrieval.candidates import CandidatePool
from ai_video_editor.style.features import ProjectNorms, shot_features
from ai_video_editor.workspace import Workspace

ALREADY_APPLIED = "these corrections were already applied as revision"
MIN_TRANSITION = 0.04  # shorter crossfades/dips are dropped to a cut, as in the compiler


class _Op(BaseModel):
    # NaN/inf would only fail later, deep inside PlanClip; refuse them at the edge.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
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
    duration: float = Field(default=0.5, ge=0)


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
    at_index: int | None = Field(default=None, ge=0)  # V1 position
    at_seconds: float | None = Field(default=None, ge=0)  # V2 program time


class ApproveOp(_Op):
    op: Literal["approve"]


Operation = Annotated[
    KeepOp | RejectOp | TrimOp | MoveOp | ReplaceOp | TransitionOp | SpeedOp | AddOp
    | ApproveOp,
    Field(discriminator="op"),
]


class CorrectionSet(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    plan_id: str
    operations: list[Operation]
    explanation: str | None = None

    @classmethod
    def load(cls, path: Path) -> CorrectionSet:
        try:
            return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValidationError, json.JSONDecodeError) as exc:
            raise EditorError(f"invalid corrections file {path}: {exc}") from exc


EVENT_TYPE = {
    "keep": FeedbackType.KEEP, "reject": FeedbackType.REJECT, "trim": FeedbackType.TRIM,
    "move": FeedbackType.REORDER, "replace": FeedbackType.REPLACE,
    "transition": FeedbackType.TRANSITION, "speed": FeedbackType.SPEED, "add": FeedbackType.ADD,
    "approve": FeedbackType.APPROVE,
}


def relayout(plan: EditPlan, v1_order: list[PlanClip], *, clamp: bool = True) -> list[str]:
    """Recompute V1 positions in the given order (ripple); keep V2/M1 inside the program.

    Transitions belong to the incoming clip. They are clamped exactly like the compiler
    does so a corrected plan always passes the same validation as a generated one.

    With ``clamp=False`` a crossfade keeps its requested length whenever that is still
    valid (shorter than both neighbours) instead of being cut to 0.45 x the shorter
    clip. Callers that restored handles for an NLE dissolve need this: the overlap is
    what reproduces the editor's cut points, and clamping it would push later clips late.
    """
    warnings: list[str] = []
    t = 0.0
    prev: PlanClip | None = None
    for i, clip in enumerate(v1_order):
        trans = clip.transition_in
        if i == 0 and trans.type != "cut":
            warnings.append(f"{clip.id}: {trans.type} removed, it is now the first clip")
            clip.transition_in = PlanTransition()
        start = t
        if prev is not None and trans.type == "crossfade":
            d = round(min(trans.duration_seconds, 0.45 * clip.timeline_duration,
                          0.45 * prev.timeline_duration), 3)
            if (not clamp and d >= MIN_TRANSITION and d < trans.duration_seconds - 1e-6
                    and trans.duration_seconds < min(prev.timeline_duration,
                                                     clip.timeline_duration) - 1e-3):
                d = round(trans.duration_seconds, 4)
            clip.transition_in = (PlanTransition(type="crossfade", duration_seconds=d)
                                  if d >= MIN_TRANSITION else PlanTransition())
            start = t - clip.transition_in.duration_seconds
        elif prev is not None and trans.type == "dip_to_black":
            d = round(min(trans.duration_seconds, 0.9 * clip.timeline_duration,
                          0.9 * prev.timeline_duration), 3)
            clip.transition_in = (PlanTransition(type="dip_to_black", duration_seconds=d)
                                  if d >= MIN_TRANSITION else PlanTransition())
        clip.timeline_start_seconds = round(start, 4)
        t = start + clip.timeline_duration
        prev = clip
    program = t
    others = sorted((c for c in plan.clips if c.track != Track.V1),
                    key=lambda c: (c.track.value, c.timeline_start_seconds, c.id))
    kept: list[PlanClip] = []
    for clip in others:
        if clip.timeline_start_seconds >= program - 0.25:
            warnings.append(f"{clip.id} removed: it started after the new program end")
            continue
        if clip.timeline_end_seconds > program + 1e-6:
            warnings.append(f"{clip.id} shortened to end with the program")
            clip.source_end_seconds = round(
                clip.source_start_seconds + (program - clip.timeline_start_seconds) * clip.speed,
                4)
            clip.fade_out_seconds = min(clip.fade_out_seconds, clip.timeline_duration)
        kept.append(clip)
    plan.clips = [*v1_order, *kept]
    return warnings


def event_context(plan: EditPlan, project: Project, ref: dict[str, Any] | None
                  ) -> dict[str, Any]:
    """Context stored with every feedback event (shared by corrections and NLE re-import)."""
    program = max(plan.program_duration, 1e-6)
    context: dict[str, Any] = {"driver": plan.driver.value, "ordering": plan.ordering.value,
                               "content_tags": list(project.content_tags),
                               "project_id": project.id}
    if ref:
        context |= {"track": ref.get("track"), "candidate_id": ref.get("candidate_id"),
                    "position_norm": round(ref.get("timeline_start_seconds", 0) / program, 4)}
    return context


def first_free_ids(existing: set[str], prefix: str = "r") -> Iterator[str]:
    """Yield ``r001``, ``r002``... skipping ids already used (revisions of revisions)."""
    n = 0
    while True:
        n += 1
        candidate = f"{prefix}{n:03d}"
        if candidate not in existing:
            existing.add(candidate)
            yield candidate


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
        self._ids = first_free_ids({c.id for c in plan.clips})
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
                        start: float | None, end: float | None
                        ) -> tuple[str, str | None, float, float, str | None]:
        if candidate_id:
            cand = self.pool.by_id.get(candidate_id)
            if cand is None:
                raise EditorError(f"unknown candidate '{candidate_id}' (see 'ave search')")
            return (cand.media_asset_id, cand.shot_id,
                    start if start is not None else cand.source_start,
                    end if end is not None else cand.source_end, cand.id)
        if asset_id and start is not None and end is not None:
            shots = self.ws.repo.list(Shot, media_asset_id=asset_id)
            shot = _best_shot(shots, start, end)
            return asset_id, shot.id if shot else None, start, end, None
        raise EditorError("give candidate_id, or asset_id with source_start and source_end")

    def _dump(self, clip: PlanClip) -> dict[str, Any]:
        data = clip.model_dump(mode="json")
        if clip.track == Track.V1 and clip.id in self.v1_order:
            data["order_index"] = self.v1_order.index(clip.id)
        return data

    def apply(self, op: Any) -> None:
        name = op.op
        before: dict[str, Any] | None = None
        after: dict[str, Any] | None = None
        clip_id = getattr(op, "clip_id", None)
        if clip_id:
            before = self._dump(self.clip(clip_id))
        if name in ("keep", "approve"):
            after = before
        elif name == "reject":
            self.plan.clips = [c for c in self.plan.clips if c.id != clip_id]
            self.v1_order = [i for i in self.v1_order if i != clip_id]
        elif name == "trim":
            c = self.clip(clip_id)
            if op.source_start is None and op.source_end is None:
                raise EditorError(f"trim {clip_id}: give source_start and/or source_end")
            if op.source_start is not None:
                c.source_start_seconds = round(op.source_start, 4)
            if op.source_end is not None:
                c.source_end_seconds = round(op.source_end, 4)
            if c.source_end_seconds <= c.source_start_seconds:
                raise EditorError(f"trim {clip_id}: source end must be after source start")
            after = self._dump(c)
        elif name == "move":
            c = self.clip(clip_id)
            if c.track != Track.V1:
                raise EditorError("only V1 clips can be reordered; trim V2 positions instead")
            self.v1_order.remove(c.id)
            self.v1_order.insert(min(op.to_index, len(self.v1_order)), c.id)
            after = self._dump(c)
        elif name == "replace":
            c = self.clip(clip_id)
            asset_id, shot_id, s, e, cand = self._resolve_source(
                op.candidate_id, op.asset_id, op.source_start, op.source_end)
            if op.source_end is None and cand is not None and c.track != Track.M1:
                e = min(e, s + c.timeline_duration * c.speed)  # keep the slot length
            c.media_asset_id, c.shot_id, c.candidate_id = asset_id, shot_id, cand
            c.source_start_seconds, c.source_end_seconds = round(s, 4), round(e, 4)
            c.rationale = f"replaced by user{': ' + op.note if op.note else ''}"
            c.evidence_refs, c.score = [], None
            after = self._dump(c)
        elif name == "transition":
            c = self.clip(clip_id)
            if c.track != Track.V1:
                raise EditorError(f"transition {clip_id}: transitions are only supported on V1")
            if op.type != "cut" and op.duration < MIN_TRANSITION:
                raise EditorError(f"transition {clip_id}: {op.type} needs a duration of at "
                                  f"least {MIN_TRANSITION}s")
            c.transition_in = PlanTransition(
                type=op.type, duration_seconds=0.0 if op.type == "cut" else op.duration)
            after = self._dump(c)
        elif name == "speed":
            c = self.clip(clip_id)
            c.speed = op.speed
            after = self._dump(c)
        elif name == "add":
            asset_id, shot_id, s, e, cand = self._resolve_source(
                op.candidate_id, op.asset_id, op.source_start, op.source_end)
            if op.track == "V2" and op.at_seconds is None:
                raise EditorError("adding a V2 cutaway needs at_seconds")
            new = PlanClip(id=next(self._ids), track=Track(op.track), media_asset_id=asset_id,
                           shot_id=shot_id, candidate_id=cand, source_start_seconds=round(s, 4),
                           source_end_seconds=round(e, 4),
                           timeline_start_seconds=op.at_seconds or 0.0,
                           use_source_audio=op.track == "V1",
                           rationale=f"added by user{': ' + op.note if op.note else ''}")
            if op.track == "V1":
                index = op.at_index if op.at_index is not None else len(self.v1_order)
                self.v1_order.insert(min(index, len(self.v1_order)), new.id)
            self.plan.clips.append(new)
            clip_id = new.id
            after = self._dump(new)
        self.events.append(self._event(name, clip_id, before, after, op.note))

    def _event(self, name: str, clip_id: str | None, before: dict[str, Any] | None,
               after: dict[str, Any] | None, note: str | None) -> FeedbackEvent:
        return FeedbackEvent(
            id=new_id("fb"), edit_plan_id=self.original.id,
            profile_id=self.original.planner.profile_id, event_type=EVENT_TYPE[name],
            clip_id=clip_id, original_decision=before, revised_decision=after,
            context=event_context(self.original, self.project, before or after),
            explanation=note, source=self.source, created_at=utcnow(),
        )


def _best_shot(shots: list[Shot], start: float, end: float) -> Shot | None:
    best, best_overlap = None, 0.0
    for shot in shots:
        overlap = min(end, shot.source_end_seconds) - max(start, shot.source_start_seconds)
        if overlap > best_overlap:
            best, best_overlap = shot, overlap
    return best


def finalize_revision(ws: Workspace, original: EditPlan, revised: EditPlan, *, planner: str,
                      note: str, warnings: list[str]) -> None:
    """Give a revised plan its own identity and validate it (raises with every error)."""
    revised.id = new_id("plan")
    revised.parent_plan_id = original.id
    revised.created_at = utcnow()
    revised.planner = PlannerInfo(
        name=planner, version="1", profile_id=original.planner.profile_id,
        profile_version=original.planner.profile_version,
        conditions=dict(original.planner.conditions))
    # The user's revision defines the length; keep the original tolerance for reporting.
    revised.target_duration_seconds = round(max(revised.program_duration, 0.1), 3)
    out = revised.output
    if out.fade_in_seconds + out.fade_out_seconds > revised.program_duration:
        out.fade_in_seconds = out.fade_out_seconds = 0.0
        warnings.append("program fades removed: longer than the revised program")
    revised.notes = [*original.notes, note]
    revised.warnings = list(warnings)
    report = validate_plan(ws, revised, profile=plan_profile(ws, original))
    if not report.ok:
        raise PlanValidationError(
            "the revised plan is invalid: " + "; ".join(report.errors), report.errors)
    revised.warnings += [w for w in report.warnings if w not in revised.warnings]


def apply_corrections(ws: Workspace, plan: EditPlan, operations: list[Any], *,
                      source: str = "cli", explanation: str | None = None,
                      persist: bool = True) -> tuple[EditPlan, list[FeedbackEvent], list[str]]:
    """Apply operations to a copy of ``plan``; persist the revision, events and examples.

    The original plan is never modified. Nothing is saved when any operation fails or
    the revision does not validate. Re-applying the same operations to the same plan is
    idempotent: the earlier identical revision and its events are returned, not saved again.
    """
    if not operations:
        raise EditorError("no corrections given")
    applier = _Applier(ws, plan, source)
    for op in operations:
        applier.apply(op)
    revised = applier.plan
    by_id = {c.id: c for c in revised.clips}
    warnings = relayout(revised, [by_id[i] for i in applier.v1_order])
    events = _final_events(plan, applier, revised, warnings)
    finalize_revision(
        ws, plan, revised, planner="revision",
        note=f"revision of {plan.id}: {len(operations)} correction(s)"
        + (f" — {explanation}" if explanation else ""), warnings=warnings)
    for event in events:
        event.revised_plan_id = revised.id
        if explanation and not event.explanation:
            event.explanation = explanation
    if persist:
        # Re-applying the same corrections must not count the same feedback twice (it would
        # inflate learned adjustments and retrieval evidence), so an identical earlier
        # revision is returned instead of saving a duplicate.
        previous = identical_revision(ws, plan, revised, events)
        if previous is not None:
            prior, prior_events = previous
            return prior, prior_events, [
                *prior.warnings,
                f"{ALREADY_APPLIED} {prior.id}; nothing new was recorded"]
        persist_revision(ws, revised, events)
    return revised, events, warnings


def _final_events(plan: EditPlan, applier: _Applier, revised: EditPlan,
                  warnings: list[str]) -> list[FeedbackEvent]:
    """Events describing what the saved revision actually contains.

    Operations are recorded as they are applied, but relayout can still drop a transition,
    clamp it, or remove a cutaway that now starts after the program end, and later
    operations can change a clip an earlier one recorded. Learning from a change that never
    reached the plan would bias preferences, so each revised decision is rebuilt from the
    final clip and events whose change did not survive are dropped.
    """
    final = {c.id: c for c in revised.clips}
    v1_final = [c.id for c in revised.track_clips(Track.V1)]
    out: list[FeedbackEvent] = []
    for event in applier.events:
        if event.revised_decision is None:  # reject, approve: nothing to rebuild
            out.append(event)
            continue
        clip = final.get(event.clip_id or "")
        if clip is None:
            warnings.append(f"{event.event_type.value} on {event.clip_id} not recorded as "
                            "feedback: the clip is not in the revised plan")
            continue
        decision = clip.model_dump(mode="json")
        if clip.id in v1_final:
            decision["order_index"] = v1_final.index(clip.id)
        if (event.event_type == FeedbackType.TRANSITION and event.original_decision
                and decision["transition_in"] == event.original_decision["transition_in"]):
            warnings.append(f"transition on {clip.id} not recorded as feedback: the revised "
                            "plan keeps the original transition")
            continue
        event.revised_decision = decision
        if event.original_decision is None:  # added clips: position is now known
            event.context = event_context(plan, applier.project, decision)
        out.append(event)
    return out


def _event_key(e: FeedbackEvent) -> str:
    return json.dumps([e.event_type.value, e.clip_id, e.original_decision,
                       e.revised_decision, e.explanation], sort_keys=True, default=str)


def identical_revision(ws: Workspace, original: EditPlan, revised: EditPlan,
                       events: list[FeedbackEvent], *, planner: str = "revision"
                       ) -> tuple[EditPlan, list[FeedbackEvent]] | None:
    """An earlier ``planner`` revision of ``original`` with the same clips and feedback."""
    clips = [c.model_dump(mode="json") for c in revised.clips]
    keys = sorted(_event_key(e) for e in events)
    recorded = ws.repo.list(FeedbackEvent, edit_plan_id=original.id)
    for prior in ws.repo.list(EditPlan, parent_plan_id=original.id):
        if (prior.planner.name != planner or prior.output != revised.output
                or [c.model_dump(mode="json") for c in prior.clips] != clips):
            continue
        prior_events = [e for e in recorded if e.revised_plan_id == prior.id]
        if sorted(_event_key(e) for e in prior_events) == keys:
            return prior, prior_events
    return None


def persist_revision(ws: Workspace, revised: EditPlan, events: list[FeedbackEvent]) -> None:
    with ws.repo.transaction():
        save_plan(ws, revised)
        ws.repo.save_many(events)
        ws.repo.save_many(feedback_examples(ws, events))


def apply_correction_set(ws: Workspace, plan: EditPlan, corrections: CorrectionSet, *,
                         source: str = "corrections_file", persist: bool = True
                         ) -> tuple[EditPlan, list[FeedbackEvent], list[str]]:
    if corrections.plan_id != plan.id:
        raise EditorError(f"corrections are for plan {corrections.plan_id}, not {plan.id}")
    return apply_corrections(ws, plan, list(corrections.operations), source=source,
                             explanation=corrections.explanation, persist=persist)


def feedback_examples(ws: Workspace, events: list[FeedbackEvent]) -> list[EditExample]:
    """Kept/added/trimmed/replacement clips become positive examples, rejected ones negative.

    Features use project-wide shot norms, like reference-timeline examples and retrieval
    candidates, so similarities stay comparable. Music (M1) decisions are not footage
    selections and yield no examples.
    """
    out: list[EditExample] = []
    shots_cache: dict[str, list[Shot]] = {}
    norms_cache: dict[str, ProjectNorms] = {}
    for event in events:
        pairs: list[tuple[dict[str, Any] | None, bool]] = []
        if event.event_type in (FeedbackType.KEEP, FeedbackType.ADD, FeedbackType.TRIM):
            pairs.append((event.revised_decision, True))
        elif event.event_type == FeedbackType.REJECT:
            pairs.append((event.original_decision, False))
        elif event.event_type == FeedbackType.REPLACE:
            pairs += [(event.original_decision, False), (event.revised_decision, True)]
        for decision, selected in pairs:
            if not decision or decision.get("track") == Track.M1.value:
                continue
            asset_id = decision["media_asset_id"]
            if asset_id not in shots_cache:
                shots_cache[asset_id] = ws.repo.list(Shot, media_asset_id=asset_id)
            shots = shots_cache[asset_id]
            project_id = event.context.get("project_id") or (shots[0].project_id if shots
                                                             else None)
            if project_id and project_id not in norms_cache:
                norms_cache[project_id] = ProjectNorms.from_shots(
                    ws.repo.list(Shot, project_id=project_id))
            norms = norms_cache.get(project_id or "", ProjectNorms())
            start, end = decision["source_start_seconds"], decision["source_end_seconds"]
            shot = _best_shot(shots, start, end)
            out.append(EditExample(
                id=new_id("ex"), feedback_event_id=event.id, media_asset_id=asset_id,
                shot_id=shot.id if shot else None, selected=selected,
                category="overlay" if decision.get("track") == Track.V2.value else
                ("speech" if shot and (shot.speech_ratio or 0) >= 0.5 else "visual"),
                track=decision.get("track", "V1"),
                position_norm=event.context.get("position_norm"),
                timeline_duration_seconds=(end - start) / decision.get("speed", 1.0),
                source_duration_seconds=end - start,
                in_offset_norm=((start - shot.source_start_seconds) / shot.duration_seconds
                                if shot and shot.duration_seconds > 0 else None),
                transition_in=(decision.get("transition_in") or {}).get("type"),
                features=shot_features(shot, norms) if shot else {},
                text=(shot.transcript_text or "") if shot else "",
                content_tags=list(event.context.get("content_tags", [])),
                provenance=Provenance.FEEDBACK,
            ))
    return out


def parse_cli_ops(reject: tuple[str, ...], keep: tuple[str, ...], trim: tuple[str, ...],
                  move: tuple[str, ...], replace: tuple[str, ...], transition: tuple[str, ...],
                  speed: tuple[str, ...], note: str | None) -> list[Any]:
    """Turn ``ave plan edit`` flags (``c003:1.2:3.4`` style) into operations.

    Order is fixed (keep, reject, trim, replace, transition, speed, move) so the same
    flags always produce the same revision.
    """
    ops: list[Any] = []

    def parts(value: str, n: int, what: str) -> list[str]:
        items = value.split(":")
        if len(items) < n or not items[0]:
            raise EditorError(f"--{what} expects {n} ':'-separated values, got '{value}'")
        return items

    try:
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
            ops.append(TransitionOp.model_validate({
                "op": "transition", "clip_id": items[0], "type": items[1],
                "duration": float(items[2]) if len(items) > 2 and items[2] else 0.5,
                "note": note}))
        for v in speed:
            cid, s = parts(v, 2, "speed")[:2]
            ops.append(SpeedOp(op="speed", clip_id=cid, speed=float(s), note=note))
        for v in move:
            cid, idx = parts(v, 2, "move")[:2]
            ops.append(MoveOp(op="move", clip_id=cid, to_index=int(idx), note=note))
    except (ValueError, ValidationError) as exc:
        raise EditorError(f"invalid edit flag: {exc}") from exc
    return ops


def correction_template(plan: EditPlan) -> dict[str, Any]:
    """An example corrections document for ``plan`` using its real clip ids."""
    v1 = plan.track_clips(Track.V1)
    ops: list[dict[str, Any]] = []
    if v1:
        ops.append({"op": "keep", "clip_id": v1[0].id, "note": "why this clip works"})
    if len(v1) > 1:
        c = v1[1]
        shorter = round(c.source_end_seconds - min(0.5, c.source_duration / 4), 3)
        ops.append({"op": "trim", "clip_id": c.id, "source_start": c.source_start_seconds,
                    "source_end": shorter, "note": "tighter out-point"})
    if len(v1) > 2:
        ops.append({"op": "transition", "clip_id": v1[2].id, "type": "crossfade",
                    "duration": 0.5})
    if len(v1) > 3:
        ops.append({"op": "move", "clip_id": v1[3].id, "to_index": 1})
        ops.append({"op": "reject", "clip_id": v1[-1].id, "note": "why it does not fit"})
    doc = {"plan_id": plan.id, "operations": ops,
           "explanation": "Example only: edit or delete operations, then run "
                          f"'ave feedback apply {plan.id} <this file>'. Other ops: replace "
                          "(clip_id + candidate_id from 'ave search'), speed, add, approve."}
    CorrectionSet.model_validate(doc)  # the template must always be loadable
    return doc
