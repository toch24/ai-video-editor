"""Deterministic planner. Works for any content type with no model at all.

Strategy by edit driver (see ADR 0003):
- speech/mixed: select sentence-aligned speech units section by section, order them,
  pad them with the creator's lead-in/tail, cover jump cuts and add cutaways at the
  creator's rate, optionally open with a picture/music intro;
- music/visual: build slots from the creator's shot-length distribution and pacing
  curve (snapped to the beat grid when cutting to music), then fill slots with the
  best-ranked shots while respecting the ordering strategy;
- script ordering: match speech units to script lines and assemble the best take of
  each line in script order (narrative/scripted content).

It is also the fallback whenever an LLM planner is unavailable or produces an invalid
plan, and the "generic baseline" in evaluations when run without a profile.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ai_video_editor.domain.plan import EditPlan, PlanTransition, Track
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.planning.compiler import Placement, compile_plan, planner_info, program_length
from ai_video_editor.planning.context import PlanningContext, log_quantile_sequence
from ai_video_editor.retrieval.candidates import Candidate, near_duplicate
from ai_video_editor.retrieval.text import BM25, tokenize

PLANNER_NAME = "baseline"
PLANNER_VERSION = "1"


def plan_baseline(ctx: PlanningContext) -> EditPlan:
    warnings: list[str] = []
    if ctx.ordering == Ordering.SCRIPT:
        placements = script_assembly(ctx, warnings)
        speechy = True
    elif ctx.driver in (EditDriver.SPEECH, EditDriver.MIXED) and any(
            c.kind == "speech" for c in ctx.ranked):
        placements = speech_backbone(ctx, warnings)
        speechy = True
    else:
        music_cut = ctx.driver == EditDriver.MUSIC and bool(ctx.music)
        placements = picture_sequence(ctx, ctx.target, warnings, on_beat=music_cut,
                                      mute_source=music_cut)
        speechy = False
    if speechy:
        placements += cutaways(ctx, placements)
    apply_transitions(ctx, placements)
    program = program_length(placements)
    placements += music_bed(ctx, program, warnings, under_speech=speechy)
    target = ctx.target
    if program < ctx.target - ctx.tolerance:
        warnings.append(
            f"only {program:.1f}s of usable material for a {ctx.target:.1f}s target; "
            f"target reduced to {program:.1f}s"
        )
        target = program
    elif program > ctx.target + ctx.tolerance:
        warnings.append(f"assembly is {program:.1f}s, longer than the {ctx.target:.1f}s target")
        if not ctx.request.strict_duration:
            target = program
    return compile_plan(ctx, placements, planner_info(ctx, PLANNER_NAME, PLANNER_VERSION),
                        target=target, warnings=warnings)


# ---------------------------------------------------------------------- speech


def _sections(units: list[Candidate], n: int) -> list[list[Candidate]]:
    """Split order-sorted units into ``n`` contiguous groups of similar duration."""
    if not units:
        return []
    ordered = sorted(units, key=lambda c: c.order_key)
    total = sum(c.duration for c in ordered)
    groups: list[list[Candidate]] = [[]]
    acc = 0.0
    for c in ordered:
        if acc >= total * len(groups) / n and len(groups) < n and groups[-1]:
            groups.append([])
        groups[-1].append(c)
        acc += c.duration
    return groups


def select_speech_units(ctx: PlanningContext, units: list[Candidate], budget: float
                        ) -> list[tuple[Candidate, float, float]]:
    """Choose (unit, start, end) ranges, never cutting inside a sentence."""
    pad = max(0.0, ctx.pad_pre) + max(0.0, ctx.pad_post)
    total = sum(c.duration + pad for c in units)
    chosen: list[tuple[Candidate, float, float]] = []
    if total <= budget:
        for c in sorted(units, key=lambda c: -c.score):
            if not any(near_duplicate(c, o) for o, _, _ in chosen):
                chosen.append((c, c.source_start, c.source_end))
        return chosen
    n_sections = int(np.clip(round(budget / 40.0), 1, 12))
    sections = _sections(units, n_sections)
    weights = [sum(c.score * c.duration for c in g) for g in sections]
    wsum = sum(weights) or 1.0
    used = 0.0
    leftovers: list[Candidate] = []
    for group, weight in zip(sections, weights, strict=True):
        section_budget = budget * weight / wsum
        spent = 0.0
        for c in sorted(group, key=lambda c: -c.score):
            if any(near_duplicate(c, o) for o, _, _ in chosen):
                continue
            remaining = section_budget - spent
            if c.duration + pad <= remaining * 1.15:
                chosen.append((c, c.source_start, c.source_end))
                spent += c.duration + pad
            elif remaining >= 3.0 and len(c.sentences) > 1:
                start, end = ctx.pool.sentence_trim(c, remaining - pad)
                if end - start + pad <= remaining * 1.15:
                    chosen.append((c, start, end))
                    spent += end - start + pad
            else:
                leftovers.append(c)
        used += spent
    for c in sorted(leftovers, key=lambda c: -c.score):
        if used >= budget - ctx.tolerance:
            break
        if any(o.id == c.id or near_duplicate(c, o) for o, _, _ in chosen):
            continue
        if used + c.duration + pad <= budget + ctx.tolerance:
            chosen.append((c, c.source_start, c.source_end))
            used += c.duration + pad
    return chosen


def _speech_placements(ctx: PlanningContext, ranges: list[tuple[Candidate, float, float]],
                       rationale_prefix: str = "speech", pad_scale: float = 1.0
                       ) -> list[Placement]:
    out: list[Placement] = []
    for c, start, end in ranges:
        asset = ctx.pool.assets[c.media_asset_id]
        s = max(0.0, start - ctx.pad_pre * pad_scale)
        e = min(asset.duration_seconds or end, end + ctx.pad_post * pad_scale)
        prev = out[-1] if out else None
        if prev and prev.media_asset_id == c.media_asset_id and s <= prev.source_end + 0.05 \
                and s >= prev.source_start:
            prev.source_end = max(prev.source_end, e)  # contiguous material: one clip
            prev.rationale = (prev.rationale or "") + " (+ following sentence)"
            continue
        words = " ".join(c.text.split()[:12])
        out.append(Placement(
            media_asset_id=c.media_asset_id, source_start=s, source_end=e,
            candidate_id=c.id, shot_id=c.shot_id,
            rationale=f"{rationale_prefix}: \"{words}…\" — {c.explanation}",
            evidence=c.evidence, score=c.score,
        ))
    return out


def speech_backbone(ctx: PlanningContext, warnings: list[str]) -> list[Placement]:
    speech = [c for c in ctx.ranked if c.kind == "speech"]
    intro_len = 0.0
    # Only open with a picture/music intro when the creator's own edits do so.
    intro_ratio = ctx.stats.intro_speech_ratio
    wants_intro = ctx.driver == EditDriver.MIXED and intro_ratio is not None \
        and intro_ratio.value < 0.3
    if wants_intro and any(c.kind == "visual" for c in ctx.ranked):
        intro_len = float(np.clip(0.1 * ctx.target, 3.0, 15.0))
    ranges = select_speech_units(ctx, speech, ctx.target - intro_len)
    ranges.sort(key=lambda r: r[0].order_key)
    body = _speech_placements(ctx, ranges)
    if intro_len:
        intro = picture_sequence(ctx, intro_len, warnings, exclude={c.id for c, _, _ in ranges},
                                 label="intro", on_beat=bool(ctx.music),
                                 mute_source=bool(ctx.music))
        return intro + body
    return body


# ---------------------------------------------------------------------- script


def script_assembly(ctx: PlanningContext, warnings: list[str]) -> list[Placement]:
    lines = ctx.script_lines()
    if not lines:
        warnings.append("script has no usable lines; falling back to chronological order")
        return speech_backbone(ctx, warnings)
    speech = [c for c in ctx.ranked if c.kind == "speech"]
    index = BM25(lines)
    line_tokens = [set(tokenize(line)) for line in lines]
    by_line: dict[int, list[tuple[float, Candidate]]] = {}
    for c in speech:
        raw = index.scores(c.text)
        if not raw or max(raw) <= 0:
            continue
        best = int(np.argmax(raw))
        tokens = set(tokenize(c.text))
        overlap = len(tokens & line_tokens[best]) / max(1, len(line_tokens[best] | tokens))
        if overlap >= 0.3:
            by_line.setdefault(best, []).append((overlap, c))
    chosen: list[tuple[int, Candidate]] = []
    missing = 0
    for i in range(len(lines)):
        takes = sorted(by_line.get(i, []), key=lambda t: (-(t[1].score + 0.5 * t[0])))
        take = next((c for _, c in takes if all(c.id != o.id for _, o in chosen)), None)
        if take is None:
            missing += 1
            continue
        chosen.append((i, take))
    if missing:
        warnings.append(f"{missing} of {len(lines)} script lines have no matching take")
    pad = max(0.0, ctx.pad_pre) + max(0.0, ctx.pad_post)
    total = sum(c.duration + pad for _, c in chosen)
    limit = ctx.target + ctx.tolerance
    pad_scale = 1.0
    if ctx.request.strict_duration and total > limit and pad > 0:
        # Tighten lead-ins/tails before giving up any line of the script.
        pad_scale = max(0.0, 1.0 - (total - limit) / (pad * len(chosen)))
        total = sum(c.duration + pad * pad_scale for _, c in chosen)
        if pad_scale < 1.0:
            ctx.notes.append(f"script: speech padding tightened to {pad_scale:.0%} to fit")
    if ctx.request.strict_duration and total > limit:
        dropped = []
        for i, c in sorted(chosen, key=lambda t: t[1].score):
            if total <= ctx.target + ctx.tolerance:
                break
            chosen.remove((i, c))
            dropped.append(i + 1)
            total -= c.duration + pad * pad_scale
        warnings.append(f"dropped script lines {sorted(dropped)} to fit the target duration; "
                        "use --no-strict-duration to keep every line")
    ctx.notes.append(f"script: {len(chosen)} lines assembled from best takes")
    ranges = [(c, c.source_start, c.source_end) for _, c in chosen]
    return _speech_placements(ctx, ranges, rationale_prefix="script line", pad_scale=pad_scale)


# ---------------------------------------------------------------------- picture


def _slot_lengths(ctx: PlanningContext, duration: float, start_offset: float, *,
                  on_beat: bool) -> list[float]:
    """Target shot lengths filling ``duration`` (beat-aligned when cutting to music)."""
    beats = [b for b in ctx.beat_grid() if b >= start_offset - 1e-6] if on_beat else []
    qs = log_quantile_sequence(max(4, int(duration / max(ctx.shot_dist.p10, 0.3)) + 4),
                               ctx.request.seed)
    lengths: list[float] = []
    t = start_offset
    end = start_offset + duration
    i = 0
    while t < end - 1e-6 and i < len(qs):
        pos = (t - start_offset) / duration
        length = ctx.shot_length(pos, qs[i])
        if beats:
            if ctx.beats_per_shot is not None:
                period = _local_period(beats, t)
                if period:
                    length = max(1, round(ctx.beats_per_shot.quantile(qs[i]))) * period
            target = t + length
            candidates = [b for b in beats if b >= t + ctx.min_shot - 1e-6]
            if candidates:
                snapped = min(candidates, key=lambda b: abs(b - target))
                length = snapped - t
        if t + length > end - ctx.min_shot:  # don't leave a sliver at the end
            length = end - t
        lengths.append(length)
        t += length
        i += 1
    return lengths


def _local_period(beats: list[float], t: float) -> float | None:
    after = [b for b in beats if b >= t][:5]
    if len(after) < 2:
        return None
    return float(np.median(np.diff(after)))


def picture_sequence(ctx: PlanningContext, duration: float, warnings: list[str], *,
                     exclude: set[str] | None = None, label: str = "visual",
                     on_beat: bool = False, mute_source: bool = False) -> list[Placement]:
    exclude = exclude or set()
    pool = [c for c in ctx.ranked if c.kind == "visual" and c.id not in exclude]
    if not pool:
        pool = [c for c in ctx.ranked if c.id not in exclude]
        if pool:
            warnings.append("no non-speech shots; using speech footage as picture")
    if not pool:
        warnings.append("no footage candidates available")
        return []
    slots = _slot_lengths(ctx, duration, 0.0, on_beat=on_beat)
    ordered_mode = ctx.ordering in (Ordering.CHRONOLOGICAL, Ordering.SOURCE, Ordering.SCRIPT)
    ordered = sorted(pool, key=lambda c: c.order_key)
    rank_of = {c.id: i for i, c in enumerate(ordered)}
    used: list[Candidate] = []
    last_index = -1
    out: list[Placement] = []
    t = 0.0
    beats = ctx.beat_grid() if on_beat else []
    i = 0
    while t < duration - 1e-6:
        slot = slots[i] if i < len(slots) else ctx.shot_length(t / duration, 0.5)
        slot = min(slot, duration - t)
        i += 1
        position = t / duration
        expected = position * len(ordered)
        window = max(2.0, len(ordered) / max(len(slots), 1))

        def eligible(c: Candidate, slot: float = slot) -> bool:
            if any(c.id == u.id or near_duplicate(c, u) for u in used):
                return False
            return c.duration >= min(slot, ctx.min_shot)

        choice = None
        if ordered_mode:
            # Leave enough later material for the slots still to fill, so picking a
            # strong shot never strands the rest of the sequence.
            still_needed = max(0, math.ceil((duration - t - slot) / max(ctx.shot_dist.median,
                                                                        ctx.min_shot)))
            max_rank = max(last_index + 1, len(ordered) - 1 - still_needed)
            later = [c for c in ordered[last_index + 1:] if eligible(c)]
            nearby = [c for c in later
                      if abs(rank_of[c.id] - expected) <= window and rank_of[c.id] <= max_rank]
            if not nearby:
                nearby = [c for c in later if rank_of[c.id] <= max_rank][:3] or later[:1]
            if nearby:
                fits = [c for c in nearby if c.duration >= slot]
                choice = max(fits or nearby, key=lambda c: c.score)
        else:
            fits = [c for c in pool if eligible(c) and c.duration >= slot]
            rest = [c for c in pool if eligible(c)]
            choice = max(fits or rest, key=lambda c: c.score) if (fits or rest) else None
        if choice is None:
            break
        length = slot
        if choice.duration < length:
            length = choice.duration
            if beats:
                fitting = [b - t for b in beats if ctx.min_shot <= b - t <= choice.duration]
                if fitting:
                    length = max(fitting)
        start, end = ctx.pool.best_window(choice, length, ctx.offset_prior)
        used.append(choice)
        last_index = max(last_index, rank_of[choice.id])
        beat_note = " (cut on beat)" if beats and any(abs(b - (t + length)) < 0.02
                                                      for b in beats) else ""
        out.append(Placement(
            media_asset_id=choice.media_asset_id, source_start=start, source_end=end,
            candidate_id=choice.id, shot_id=choice.shot_id,
            use_source_audio=not mute_source,
            rationale=f"{label}: {choice.filename} {length:.2f}s slot{beat_note} — "
                      f"{choice.explanation}",
            evidence=choice.evidence, score=choice.score,
        ))
        t += length
    if t < duration - ctx.tolerance:
        warnings.append(f"ran out of distinct shots after {t:.1f}s of {duration:.1f}s")
    return out


# ---------------------------------------------------------------------- cutaways


def cutaways(ctx: PlanningContext, placements: list[Placement]) -> list[Placement]:
    """B-roll over speech: cover jump cuts and add cutaways at the creator's rate."""
    v1 = [p for p in placements if p.track == Track.V1]
    program = sum(p.duration for p in v1)
    count = int(round(ctx.overlays_per_minute * program / 60.0))
    broll = [c for c in ctx.ranked if c.kind == "visual"
             and all(c.id != p.candidate_id for p in v1)]
    if count <= 0 or not broll or program < 4.0:
        return []
    bounds, t = [], 0.0
    for a, b in itertools.pairwise(v1):
        t += a.duration
        bounds.append((t, a, b))
    jumps: list[tuple[float, Placement | None]] = [
        (t, b) for t, a, b in bounds if a.media_asset_id == b.media_asset_id
    ] if ctx.cover_jump_cuts else []
    extra = max(0, count - len(jumps))
    spread: list[tuple[float, Placement | None]] = [
        ((k + 1) * program / (extra + 1), None) for k in range(extra)]
    points = sorted(jumps + spread, key=lambda p: p[0])

    texts = [f"{c.text} {c.description}" for c in broll]
    index = BM25(texts) if texts else None
    qs = log_quantile_sequence(len(points), ctx.request.seed + 7)
    out: list[Placement] = []
    taken: list[tuple[float, float]] = []
    used: list[Candidate] = []
    for (t, near), q in zip(points, qs, strict=False):
        length = float(np.clip(ctx.overlay_dist.quantile(q), 1.0, 6.0))
        start = float(np.clip(t - 0.4 * length, 0.5, max(0.5, program - length - 0.5)))
        end = start + length
        if any(start < b + 0.5 and end > a - 0.5 for a, b in taken):
            continue
        spoken = _speech_at(ctx, v1, t)
        relevance = index.normalized_scores(spoken) if index and spoken else [0.0] * len(broll)
        best, best_score = None, -math.inf
        for c, rel in zip(broll, relevance, strict=True):
            if any(c.id == u.id or near_duplicate(c, u) for u in used) or c.duration < 1.0:
                continue
            score = 0.6 * c.score + 0.4 * rel
            if score > best_score:
                best, best_score = c, score
        if best is None:
            break
        length = min(length, best.duration)
        s, e = ctx.pool.best_window(best, length, ctx.offset_prior)
        used.append(best)
        taken.append((start, start + length))
        why = "covers a jump cut" if near is not None and ctx.cover_jump_cuts else "cutaway"
        out.append(Placement(
            media_asset_id=best.media_asset_id, source_start=s, source_end=e, track=Track.V2,
            timeline_start=start, candidate_id=best.id, shot_id=best.shot_id,
            use_source_audio=False,
            rationale=f"{why}: {best.filename} — {best.explanation}",
            evidence=best.evidence, score=best.score,
        ))
    return out


def _speech_at(ctx: PlanningContext, v1: list[Placement], t: float) -> str:
    """Transcript text of the primary clip playing around program time ``t``."""
    acc = 0.0
    for p in v1:
        if acc <= t < acc + p.duration + 1e-6:
            cand = ctx.pool.by_id.get(p.candidate_id or "")
            return cand.text if cand else ""
        acc += p.duration
    return ""


# ---------------------------------------------------------------------- transitions, music


def apply_transitions(ctx: PlanningContext, placements: list[Placement]) -> None:
    v1 = [p for p in placements if p.track == Track.V1]
    if len(v1) < 2 or not ctx.transition_rates:
        return
    candidates = []
    for i in range(1, len(v1)):
        a, b = v1[i - 1], v1[i]
        if a.media_asset_id == b.media_asset_id:
            continue  # never dissolve inside a continuous take
        ka = ctx.pool.assets.get(a.media_asset_id)
        kb = ctx.pool.assets.get(b.media_asset_id)
        gap = 0.0
        if ka and kb and ka.creation_time and kb.creation_time:
            gap = abs((kb.creation_time - ka.creation_time).total_seconds())
        candidates.append((gap, i))
    candidates.sort(key=lambda g: (-g[0], g[1]))
    n_cuts = len(v1) - 1
    taken: set[int] = set()
    for kind, rate in sorted(ctx.transition_rates.items(), key=lambda kv: -kv[1]):
        n = int(round(rate * n_cuts))
        for _, i in [c for c in candidates if c[1] not in taken][:n]:
            v1[i].transition = PlanTransition(type=kind,  # type: ignore[arg-type]
                                              duration_seconds=ctx.transition_seconds[kind])
            taken.add(i)


def music_bed(ctx: PlanningContext, program: float, warnings: list[str], *,
              under_speech: bool) -> list[Placement]:
    if not ctx.music or program <= 0:
        return []
    out: list[Placement] = []
    t = 0.0
    for track in ctx.music:
        if t >= program:
            break
        length = min(track.duration, program - t)
        out.append(Placement(
            media_asset_id=track.asset.id, source_start=0.0, source_end=length,
            track=Track.M1, timeline_start=t, gain_db=-8.0 if under_speech else -1.0,
            use_source_audio=True,
            rationale=f"music bed: {track.asset.filename}",
        ))
        t += length
    if out:
        out[-1].fade_out = min(1.5, out[-1].duration / 4)
    if t < program - 0.5:
        warnings.append(f"music runs out at {t:.1f}s of a {program:.1f}s program")
    return out
