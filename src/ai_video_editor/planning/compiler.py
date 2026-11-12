"""Compile ordered placements into a timed ``EditPlan``.

Planners (deterministic or LLM) only choose *what* goes where and for how long. All
timeline arithmetic happens here, so no model ever produces timeline positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlannerInfo, PlanTransition, Track
from ai_video_editor.planning.context import PlanningContext

MIN_CLIP_SECONDS = 0.2


@dataclass
class Placement:
    media_asset_id: str
    source_start: float
    source_end: float
    track: Track = Track.V1
    candidate_id: str | None = None
    shot_id: str | None = None
    timeline_start: float | None = None  # required for V2 and M1
    speed: float = 1.0
    transition: PlanTransition = field(default_factory=PlanTransition)
    use_source_audio: bool = True
    gain_db: float = 0.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    rationale: str | None = None
    evidence: list[str] = field(default_factory=list)
    score: float | None = None

    @property
    def duration(self) -> float:
        return (self.source_end - self.source_start) / self.speed


def v1_layout(placements: list[Placement]) -> list[tuple[Placement, float, PlanTransition]]:
    """(placement, program start, effective transition) for every V1 clip that compiles.

    The single source of V1 timing: ``compile_plan``, ``program_length`` and planners that
    place V2 relative to V1 all use it, so crossfade overlaps are counted the same way.
    """
    out: list[tuple[Placement, float, PlanTransition]] = []
    t = 0.0
    prev: Placement | None = None
    for p in placements:
        if p.track != Track.V1 or p.duration < MIN_CLIP_SECONDS:
            continue
        trans = p.transition
        start = t
        if prev is None or trans.type == "cut":
            trans = PlanTransition()
        elif trans.type == "crossfade":
            d = round(min(trans.duration_seconds, 0.45 * p.duration, 0.45 * prev.duration), 3)
            trans = PlanTransition(type="crossfade", duration_seconds=d) if d >= 0.04 \
                else PlanTransition()
            start = t - trans.duration_seconds
        elif trans.type == "dip_to_black":
            d = round(min(trans.duration_seconds, 0.9 * p.duration, 0.9 * prev.duration), 3)
            trans = PlanTransition(type="dip_to_black", duration_seconds=d) if d >= 0.04 \
                else PlanTransition()
        out.append((p, start, trans))
        t = start + p.duration
        prev = p
    return out


def program_length(placements: list[Placement]) -> float:
    """Length of the V1 sequence, accounting for crossfade overlaps."""
    layout = v1_layout(placements)
    if not layout:
        return 0.0
    p, start, _ = layout[-1]
    return start + p.duration


def compile_plan(
    ctx: PlanningContext,
    placements: list[Placement],
    planner: PlannerInfo,
    *,
    target: float | None = None,
    warnings: list[str] | None = None,
    notes: list[str] | None = None,
) -> EditPlan:
    clips: list[PlanClip] = []
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"c{counter:03d}"

    for p, start, trans in v1_layout(placements):
        clips.append(_clip(next_id(), p, Track.V1, round(start, 4), trans))
    program = program_length(placements)

    taken: list[tuple[float, float]] = []
    for p in sorted((p for p in placements if p.track == Track.V2),
                    key=lambda p: p.timeline_start or 0.0):
        start = max(0.0, p.timeline_start or 0.0)
        end = min(program, start + p.duration)
        if end - start < 0.5 or any(start < b and end > a for a, b in taken):
            continue
        if end < start + p.duration:  # trim the tail to the program end
            p.source_end = p.source_start + (end - start) * p.speed
        taken.append((start, end))
        clips.append(_clip(next_id(), p, Track.V2, round(start, 4), PlanTransition()))

    for p in sorted((p for p in placements if p.track == Track.M1),
                    key=lambda p: p.timeline_start or 0.0):
        start = max(0.0, p.timeline_start or 0.0)
        if start >= program:
            continue
        if start + p.duration > program:
            p.source_end = p.source_start + (program - start) * p.speed
        if p.duration >= MIN_CLIP_SECONDS:
            clips.append(_clip(next_id(), p, Track.M1, round(start, 4), PlanTransition()))

    output = ctx.output.model_copy()
    if ctx.fade_in:
        output.fade_in_seconds = min(0.5, program / 10)
    if ctx.fade_out:
        output.fade_out_seconds = min(0.8, program / 10)
    return EditPlan(
        id=new_id("plan"),
        project_id=ctx.project.id,
        planner=planner,
        driver=ctx.driver,
        ordering=ctx.ordering,
        target_duration_seconds=round(target if target is not None else ctx.target, 3),
        duration_tolerance_seconds=round(ctx.tolerance, 3),
        output=output,
        captions=ctx.captions.model_copy(),
        duck_music_under_speech=True,
        instructions=ctx.request.instructions,
        clips=clips,
        warnings=[*ctx.warnings, *(warnings or [])],
        notes=[*ctx.notes, *(notes or [])],
    )


def _clip(clip_id: str, p: Placement, track: Track, start: float,
          trans: PlanTransition) -> PlanClip:
    return PlanClip(
        id=clip_id,
        track=track,
        media_asset_id=p.media_asset_id,
        shot_id=p.shot_id,
        candidate_id=p.candidate_id,
        source_start_seconds=round(p.source_start, 4),
        source_end_seconds=round(p.source_end, 4),
        timeline_start_seconds=start,
        speed=p.speed,
        transition_in=trans,
        use_source_audio=p.use_source_audio if track != Track.V2 else False,
        gain_db=p.gain_db,
        fade_in_seconds=p.fade_in,
        fade_out_seconds=p.fade_out,
        rationale=p.rationale,
        evidence_refs=list(p.evidence),
        score=None if p.score is None else round(p.score, 4),
    )


def planner_info(ctx: PlanningContext, name: str, version: str, **extra: str | None
                 ) -> PlannerInfo:
    return PlannerInfo(
        name=name,
        version=version,
        provider=extra.get("provider"),
        model=extra.get("model"),
        prompt_hash=extra.get("prompt_hash"),
        seed=ctx.request.seed,
        profile_id=ctx.profile.id if ctx.profile else None,
        profile_version=ctx.profile.version if ctx.profile else None,
        conditions={
            "use_profile": ctx.request.use_profile,
            "use_examples": ctx.request.use_examples,
            "use_feedback": ctx.request.use_feedback,
        },
    )


def new_plan_id() -> str:
    return new_id("plan")
