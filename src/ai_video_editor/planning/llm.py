"""LLM-assisted planner: one model call per section, deterministic everything else.

The model sees a bounded table of candidate ids (never paths), the creator's profile
summary with provenance/confidence, retrieved historical examples and the brief. It
answers with candidate ids, desired durations, overlay positions and transitions.
Code then compiles the timeline (no model-produced timing), trims speech to whole
sentences, snaps cuts to beats, validates, and falls back to the baseline planner if
the result is unusable.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_video_editor.domain.plan import EditPlan, PlanTransition, Track
from ai_video_editor.domain.profile import DistStat, EditDriver, ProfileStatistics, Stat
from ai_video_editor.errors import ProviderError
from ai_video_editor.planning.baseline import (
    _sections,
    _speech_placements,
    apply_transitions,
    music_bed,
    plan_baseline,
)
from ai_video_editor.planning.compiler import (
    Placement,
    compile_plan,
    planner_info,
    program_length,
    v1_layout,
)
from ai_video_editor.planning.context import PlanningContext
from ai_video_editor.planning.providers.base import LLMProvider
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.retrieval.candidates import Candidate, diverse_top

PLANNER_NAME = "llm"
PLANNER_VERSION = "1"


class LLMClipChoice(BaseModel):
    # NaN/inf from a model must fail parsing (-> ProviderError -> baseline fallback).
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    candidate_id: str
    track: Literal["V1", "V2"] = "V1"
    duration_seconds: float | None = Field(
        default=None, description="Desired on-screen length; omit to use the whole unit.")
    in_offset_seconds: float | None = Field(
        default=None, description="Visual units only: start this far into the unit.")
    overlay_at_seconds: float | None = Field(
        default=None, description="V2 only: where the cutaway starts, in seconds from the "
        "start of the section being planned (the whole edit when it has no sections).")
    transition_in: Literal["cut", "crossfade", "dip_to_black"] = "cut"
    rationale: str = Field(description="One short sentence: why this choice.")
    evidence_refs: list[str] = Field(default_factory=list)


class LLMPlanDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    clips: list[LLMClipChoice]
    notes: str = ""


SYSTEM_PROMPT = """You are the assistant editor for one specific creator. You plan a first \
cut that matches how this creator edits, using only the candidate units provided.

How to work:
- Choose candidates by id. Never invent ids, file names, paths or timestamps.
- List V1 clips in playback order. V1 plays back to back; its total length should be \
close to the target duration.
- Speech units are cut on sentence boundaries by the system; a shorter duration keeps \
only the first whole sentences.
- Visual units can be trimmed: give duration_seconds and optionally in_offset_seconds.
- V2 cutaways show a visual unit over the V1 sound from overlay_at_seconds, counted \
from the start of the section you are planning (the start of the edit when unsectioned).
- Follow the creator profile where its confidence is medium or high; treat low \
confidence values as hints and defaults as neutral.
- Respect the requested ordering strategy and the brief.
- Keep each rationale to one sentence and cite example ids in evidence_refs when a \
choice follows a historical example."""


def _stat_summary(stats: ProfileStatistics) -> dict[str, object]:
    def dist(ds: DistStat | None) -> dict[str, object] | None:
        if ds is None:
            return None
        d = ds.distribution
        return {"median": round(d.median, 2), "p25": round(d.p25, 2), "p75": round(d.p75, 2),
                "n": d.n, "provenance": ds.provenance.value, "confidence": ds.confidence.value}

    def stat(s: Stat | None) -> dict[str, object] | None:
        if s is None:
            return None
        return {"value": round(s.value, 3), "n": s.n, "provenance": s.provenance.value,
                "confidence": s.confidence.value}

    out: dict[str, object] = {
        "timelines_analyzed": stats.timelines_analyzed,
        "shot_duration": dist(stats.shot_duration),
        "shot_duration_by_section": {k: dist(v) for k, v in stats.shot_duration_by_section.items()},
        "overlay_duration": dist(stats.overlay_duration),
        "overlays_per_minute": stat(stats.overlays_per_minute),
        "speech_coverage": stat(stats.speech_coverage),
        "jump_cut_rate": stat(stats.jump_cut_rate),
        "jump_cuts_covered": stat(stats.jump_cut_cover_rate),
        "chronology_tau": stat(stats.chronology),
        "transition_rates": {k: stat(v) for k, v in stats.transition_rates.items()},
        "beats_per_shot": dist(stats.beats_per_shot),
    }
    if stats.beat_alignment:
        b = stats.beat_alignment
        out["beat_alignment"] = {"aligned": round(b.aligned_fraction, 2),
                                 "chance": round(b.chance_fraction, 2), "lift": round(b.lift, 2),
                                 "confidence": b.confidence.value}
    return {k: v for k, v in out.items() if v not in (None, {}, [])}


def _candidate_row(c: Candidate, order_index: int) -> dict[str, object]:
    row: dict[str, object] = {
        "id": c.id, "kind": c.kind, "file": c.filename, "order": order_index,
        "duration": round(c.duration, 2), "score": round(c.score, 3),
        "why": c.explanation,
    }
    if c.text:
        row["text"] = c.text[:240]
    if c.description and c.description != c.filename:
        row["description"] = c.description[:160]
    if c.evidence:
        row["similar_examples"] = c.evidence[:3]
    return row


def build_prompt(ctx: PlanningContext, cands: list[Candidate], budget: float,
                 section: str | None) -> str:
    ordered = sorted(cands, key=lambda c: c.order_key)
    order_index = {c.id: i for i, c in enumerate(ordered)}
    beats = ctx.beat_grid()
    examples = [e for e in ctx.examples if e.selected][:12]
    brief: dict[str, object] = {
        "target_duration_seconds": round(budget, 2),
        "tolerance_seconds": round(ctx.tolerance, 2),
        "edit_driver": ctx.driver.value,
        "ordering": ctx.ordering.value,
        "instructions": ctx.request.instructions or "",
        "output": f"{ctx.output.width}x{ctx.output.height}",
        "shot_length_guidance": {
            "median": round(ctx.shot_dist.median, 2), "p25": round(ctx.shot_dist.p25, 2),
            "p75": round(ctx.shot_dist.p75, 2)},
        "cutaways_per_minute": round(ctx.overlays_per_minute, 2),
        "cover_jump_cuts": ctx.cover_jump_cuts,
        "section": section,
    }
    if beats and ctx.driver in (EditDriver.MUSIC, EditDriver.MIXED):
        period = float(np.median(np.diff(beats))) if len(beats) > 1 else None
        brief["music"] = {"beat_period_seconds": round(period, 3) if period else None,
                          "music_seconds": round(ctx.music_duration(), 1),
                          "note": "cuts will be snapped to the nearest beat"}
    payload = {
        "brief": brief,
        "creator_profile": _stat_summary(ctx.stats),
        "historical_examples": [
            {"id": e.id, "category": e.category, "section": e.section,
             "duration": round(e.timeline_duration_seconds or 0, 2),
             "transition_in": e.transition_in, "text": e.text[:120]}
            for e in examples
        ],
        "candidates": [_candidate_row(c, order_index[c.id]) for c in ordered],
    }
    return ("Plan this edit. Data (JSON):\n"
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _snap_to_beats(ctx: PlanningContext, placements: list[Placement]) -> None:
    beats = ctx.beat_grid()
    if not beats or ctx.driver != EditDriver.MUSIC:
        return
    beat_arr = np.asarray(beats)
    t = 0.0
    for p in placements:
        if p.track != Track.V1:
            continue
        cand = ctx.pool.by_id.get(p.candidate_id or "")
        end = t + p.duration
        nearest = float(beat_arr[np.argmin(np.abs(beat_arr - end))])
        new_len = nearest - t
        if cand and abs(nearest - end) <= 0.3 and new_len >= ctx.min_shot and \
                p.source_start + new_len * p.speed <= cand.source_end + 1e-6:
            p.source_end = p.source_start + new_len * p.speed
        t += p.duration


def draft_to_placements(ctx: PlanningContext, draft: LLMPlanDraft, warnings: list[str]
                        ) -> list[Placement]:
    out: list[Placement] = []
    used: set[str] = set()
    for choice in draft.clips:
        cand = ctx.pool.by_id.get(choice.candidate_id)
        numbers = (choice.duration_seconds, choice.in_offset_seconds, choice.overlay_at_seconds)
        if any(x is not None and not math.isfinite(x) for x in numbers):
            # Drafts built without validation can still carry NaN/inf; never plan with them.
            warnings.append(f"model gave a non-finite time for {choice.candidate_id!r}; skipped")
            continue
        if cand is None:
            warnings.append(f"model referenced unknown candidate {choice.candidate_id!r}; skipped")
            continue
        key = f"{choice.track}:{cand.id}"
        if key in used:
            warnings.append(f"model used {cand.id} twice on {choice.track}; second use skipped")
            continue
        used.add(key)
        rationale = f"{choice.rationale} — {cand.explanation}"
        evidence = [e for e in choice.evidence_refs if e in {x.id for x in ctx.examples}] \
            or cand.evidence
        if choice.track == "V1" and cand.kind == "speech":
            if choice.duration_seconds and choice.duration_seconds < cand.duration:
                start, end = ctx.pool.sentence_trim(cand, choice.duration_seconds)
            else:
                start, end = cand.source_start, cand.source_end
            placement = _speech_placements(ctx, [(cand, start, end)])[0]
            placement.rationale = rationale
            placement.evidence = evidence
        else:
            length = choice.duration_seconds or (
                ctx.overlay_dist.median if choice.track == "V2" else ctx.shot_dist.median)
            length = float(np.clip(length, ctx.min_shot, cand.duration))
            if choice.in_offset_seconds is not None:
                offset = float(np.clip(choice.in_offset_seconds, 0.0, cand.duration - length))
                start, end = cand.source_start + offset, cand.source_start + offset + length
            else:
                start, end = ctx.pool.best_window(cand, length, ctx.offset_prior)
            placement = Placement(
                media_asset_id=cand.media_asset_id, source_start=start, source_end=end,
                candidate_id=cand.id, shot_id=cand.shot_id, rationale=rationale,
                evidence=evidence, score=cand.score,
                use_source_audio=not (ctx.driver == EditDriver.MUSIC and ctx.music),
            )
        if choice.track == "V2":
            placement.track = Track.V2
            placement.use_source_audio = False
            if choice.overlay_at_seconds is None:
                warnings.append(f"cutaway {cand.id} had no position; skipped")
                continue
            placement.timeline_start = max(0.0, choice.overlay_at_seconds)
        else:
            placement.transition = PlanTransition(
                type=choice.transition_in,
                duration_seconds=ctx.transition_seconds.get(choice.transition_in, 0.5)
                if choice.transition_in != "cut" else 0.0)
        out.append(placement)
    return out


def _anchor_overlays(placements: list[Placement],
                     anchors: list[tuple[Placement, int, float]]) -> None:
    """Turn section-relative cutaway times into program times.

    Each section's model call sees only its own budget, so its overlay times count from
    that section's start. Resolve them against the final V1 layout (after fitting and
    crossfades): ``anchors`` holds (V2 placement, index of the section's first V1
    placement, offset).
    """
    v1 = [p for p in placements if p.track == Track.V1]
    starts = {id(p): start for p, start, _ in v1_layout(placements)}
    end = program_length(placements)
    for p, first, offset in anchors:
        section_start = next((starts[id(q)] for q in v1[first:] if id(q) in starts), end)
        p.timeline_start = max(0.0, section_start + offset)


def _fit_duration(ctx: PlanningContext, placements: list[Placement], target: float) -> None:
    """Nudge visual V1 clips (within their units) toward the target length."""
    for _ in range(3):
        diff = target - program_length(placements)
        if abs(diff) <= ctx.tolerance * 0.5:
            return
        adjustable = [p for p in placements if p.track == Track.V1
                      and (c := ctx.pool.by_id.get(p.candidate_id or "")) and c.kind == "visual"]
        if not adjustable:
            return
        share = diff / len(adjustable)
        for p in adjustable:
            cand = ctx.pool.by_id[p.candidate_id or ""]
            new_len = float(np.clip(p.duration + share, ctx.min_shot,
                                    (cand.source_end - p.source_start) / p.speed))
            p.source_end = p.source_start + new_len * p.speed


class LLMPlanner:
    def __init__(self, provider: LLMProvider, *, max_attempts: int = 2):
        self.provider = provider
        self.max_attempts = max_attempts

    def _sections(self, ctx: PlanningContext) -> list[tuple[list[Candidate], float, str | None]]:
        limit = ctx.request.max_llm_candidates
        if len(ctx.ranked) <= limit:
            return [(ctx.ranked, ctx.target, None)]
        n = min(12, math.ceil(len(ctx.ranked) / limit))
        groups = [g for g in _sections(ctx.ranked, n) if g]
        weights = [sum(c.score * c.duration for c in g) for g in groups]
        total = sum(weights) or 1.0
        out: list[tuple[list[Candidate], float, str | None]] = []
        for i, (g, w) in enumerate(zip(groups, weights, strict=True)):
            ranked = sorted(g, key=lambda c: -c.score)
            out.append((diverse_top(ranked, limit), ctx.target * w / total,
                        f"section {i + 1} of {len(groups)}"))
        return out

    def plan(self, ctx: PlanningContext) -> EditPlan:
        warnings: list[str] = []
        feedback = ""
        prompt_hashes: list[str] = []
        for attempt in range(1, self.max_attempts + 1):
            placements: list[Placement] = []
            anchors: list[tuple[Placement, int, float]] = []
            try:
                for cands, budget, section in self._sections(ctx):
                    prompt = build_prompt(ctx, cands, budget, section) + feedback
                    prompt_hashes.append(hashlib.sha256(
                        (SYSTEM_PROMPT + prompt).encode()).hexdigest()[:16])
                    draft = self.provider.generate(system=SYSTEM_PROMPT, prompt=prompt,
                                                   schema=LLMPlanDraft)
                    first_v1 = sum(1 for p in placements if p.track == Track.V1)
                    drafted = draft_to_placements(ctx, draft, warnings)
                    anchors += [(p, first_v1, p.timeline_start or 0.0)
                                for p in drafted if p.track == Track.V2]
                    placements += drafted
            except (ProviderError, ValidationError) as exc:
                # A provider that parses without wrapping schema errors lands here too.
                warnings.append(f"LLM planner failed ({exc}); used the baseline planner")
                return self._fallback(ctx, warnings)
            speechy = any(p.track == Track.V2 for p in placements) or ctx.driver in (
                EditDriver.SPEECH, EditDriver.MIXED)
            if not any(p.track == Track.V1 for p in placements):
                feedback = "\n\nYour previous answer had no usable V1 clips. Use candidate ids."
                continue
            # Beats are program times, so snap once over all sections.
            _snap_to_beats(ctx, placements)
            primary = [p for p in placements if p.track == Track.V1]
            if all(p.transition.type == "cut" for p in primary):
                apply_transitions(ctx, placements)  # model chose none: use the creator's rates
            # Fit after transitions so crossfade overlaps are part of the length.
            _fit_duration(ctx, placements, ctx.target)
            _anchor_overlays(placements, anchors)
            program = program_length(placements)
            placements += music_bed(ctx, program, warnings, under_speech=speechy)
            target = ctx.target
            attempt_warnings: list[str] = []
            if program > ctx.target + ctx.tolerance and not ctx.request.strict_duration:
                # As in the baseline: a non-strict request keeps the whole selection.
                attempt_warnings.append(
                    f"assembly is {program:.1f}s, longer than the {ctx.target:.1f}s target")
                target = program
            info = planner_info(ctx, PLANNER_NAME, PLANNER_VERSION,
                                provider=self.provider.name,
                                model=getattr(self.provider, "served_by", None)
                                or self.provider.model,
                                prompt_hash=",".join(prompt_hashes))
            plan = compile_plan(ctx, placements, info, target=target,
                                warnings=[*warnings, *attempt_warnings])
            report = validate_plan(ctx.ws, plan, profile=ctx.profile)
            if report.ok:
                if not self.provider.is_local:
                    plan.notes.append(f"planning prompt sent to {self.provider.name} "
                                      f"({self.provider.model})")
                return plan
            feedback = ("\n\nYour previous plan failed validation: " + "; ".join(report.errors[:8])
                        + f". Its V1 total was {program:.1f}s; target {ctx.target:.1f}s.")
            warnings.append(f"attempt {attempt} invalid: {report.errors[0]}")
        warnings.append("LLM plan stayed invalid; used the baseline planner")
        return self._fallback(ctx, warnings)

    @staticmethod
    def _fallback(ctx: PlanningContext, warnings: list[str]) -> EditPlan:
        plan = plan_baseline(ctx)
        plan.warnings = [*warnings, *plan.warnings]
        return plan
