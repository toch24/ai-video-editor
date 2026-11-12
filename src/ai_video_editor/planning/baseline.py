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

import bisect
import dataclasses
import itertools
import math
from collections.abc import Callable

import numpy as np

from ai_video_editor.domain.plan import EditPlan, PlanTransition, Track
from ai_video_editor.domain.profile import EditDriver, Ordering
from ai_video_editor.media.images import hamming
from ai_video_editor.planning.compiler import (
    Placement,
    compile_plan,
    planner_info,
    program_length,
    v1_layout,
)
from ai_video_editor.planning.context import PlanningContext, log_quantile_sequence
from ai_video_editor.retrieval.candidates import Candidate, near_duplicate
from ai_video_editor.retrieval.text import BM25, tokenize

PLANNER_NAME = "baseline"
PLANNER_VERSION = "1"


def plan_baseline(ctx: PlanningContext) -> EditPlan:
    warnings: list[str] = []
    if ctx.ordering == Ordering.SCRIPT:
        placements = script_assembly(ctx, warnings)
        apply_transitions(ctx, placements)
        speechy = True
    elif ctx.driver in (EditDriver.SPEECH, EditDriver.MIXED) and any(
            c.kind == "speech" for c in ctx.ranked):
        placements = _fill_to_target(
            ctx, warnings, lambda budget, w: speech_backbone(ctx, w, budget))
        speechy = True
    else:
        music_cut = ctx.driver == EditDriver.MUSIC and bool(ctx.music)
        placements = _fill_to_target(
            ctx, warnings, lambda budget, w: picture_sequence(
                ctx, budget, w, on_beat=music_cut, mute_source=music_cut))
        speechy = False
    if speechy:
        # After transitions: covers are placed against the final, crossfaded V1 timing.
        placements += cutaways(ctx, placements)
    program = program_length(placements)
    placements += music_bed(ctx, program, warnings, under_speech=speechy)
    target = ctx.target
    if program < ctx.target - ctx.tolerance:
        available = _usable_material(ctx, speechy)
        if available < ctx.target - ctx.tolerance:
            warnings.append(
                f"only {available:.1f}s of usable material for a {ctx.target:.1f}s target; "
                f"target reduced to {program:.1f}s"
            )
        else:
            warnings.append(
                f"whole sentences and shots from {available:.1f}s of material came to "
                f"{program:.1f}s, not the {ctx.target:.1f}s target; "
                f"target reduced to {program:.1f}s"
            )
        target = program
    elif program > ctx.target + ctx.tolerance:
        warnings.append(f"assembly is {program:.1f}s, longer than the {ctx.target:.1f}s target")
        if not ctx.request.strict_duration:
            target = program
    return compile_plan(ctx, placements, planner_info(ctx, PLANNER_NAME, PLANNER_VERSION),
                        target=target, warnings=warnings)


def _fill_to_target(ctx: PlanningContext, warnings: list[str],
                    build: Callable[[float, list[str]], list[Placement]]) -> list[Placement]:
    """Build V1 for a budget, add the creator's transitions, and rebuild with a larger
    budget when crossfade overlaps still leave the program short of the target."""
    budget = ctx.target
    base = len(ctx.notes)  # builders may add notes; keep only the chosen attempt's
    best: tuple[float, list[Placement], list[str], list[str]] | None = None
    for _ in range(3):
        attempt_warnings: list[str] = []
        del ctx.notes[base:]
        placements = build(budget, attempt_warnings)
        apply_transitions(ctx, placements)
        _extend_into_handles(ctx, placements)
        program = program_length(placements)
        miss = abs(program - ctx.target)
        if ctx.request.strict_duration and program > ctx.target + ctx.tolerance:
            miss += 1e6  # a strict plan must never run long
        if best is None or miss < best[0]:
            best = (miss, placements, attempt_warnings, ctx.notes[base:])
        short = ctx.target - program
        assembled = sum(p.duration for p in placements if p.track == Track.V1)
        if short <= 0.5 * ctx.tolerance or assembled < budget - ctx.tolerance:
            break  # on target, or the material itself ran out
        budget += short
    assert best is not None
    ctx.notes[base:] = best[3]
    warnings += best[2]
    return best[1]


def _usable_material(ctx: PlanningContext, speechy: bool) -> float:
    """Upper bound on what the planner could have assembled, for honest warnings."""
    if speechy:
        pad = max(0.0, ctx.pad_pre) + max(0.0, ctx.pad_post)
        speech = [ctx.speech_length(c) + pad for c in ctx.ranked if c.kind == "speech"]
        if speech:
            return sum(speech)
    visual = [c.duration for c in ctx.ranked if c.kind == "visual"]
    return sum(visual) if visual else sum(c.duration for c in ctx.ranked)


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
                        ) -> tuple[list[tuple[Candidate, float, float]], float]:
    """Choose (unit, start, end) ranges, never cutting inside a sentence.

    Returns the ranges and the share of the creator's speech padding to keep. Lengths
    are counted after pause tightening (``PlanningContext.speech_length``).
    """
    pad = max(0.0, ctx.pad_pre) + max(0.0, ctx.pad_post)
    length = ctx.speech_length
    total = sum(length(c) + pad for c in units)
    chosen: list[tuple[Candidate, float, float]] = []
    if total <= budget:
        for c in sorted(units, key=lambda c: -c.score):
            if not any(near_duplicate(c, o) for o, _, _ in chosen):
                chosen.append((c, c.source_start, c.source_end))
        return chosen, 1.0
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
            if length(c) + pad <= remaining * 1.15:
                chosen.append((c, c.source_start, c.source_end))
                spent += length(c) + pad
            elif remaining >= 3.0 and len(c.sentences) > 1:
                start, end = ctx.sentence_trim(c, remaining - pad)
                if length(c, start, end) + pad <= remaining * 1.15:
                    chosen.append((c, start, end))
                    spent += length(c, start, end) + pad
            else:
                leftovers.append(c)
        used += spent
    for c in sorted(leftovers, key=lambda c: -c.score):
        if used >= budget - ctx.tolerance:
            break
        if any(o.id == c.id or near_duplicate(c, o) for o, _, _ in chosen):
            continue
        if used + length(c) + pad <= budget + ctx.tolerance:
            chosen.append((c, c.source_start, c.source_end))
            used += length(c) + pad
    return _fit_speech(ctx, chosen, units, budget, pad)


# Keep at least this share of the creator's lead-in/tail when tightening to fit, so the
# first and last words of a sentence are never clipped.
MIN_PAD_SCALE = 0.5


def _fit_speech(ctx: PlanningContext, chosen: list[tuple[Candidate, float, float]],
                units: list[Candidate], budget: float, pad: float
                ) -> tuple[list[tuple[Candidate, float, float]], float]:
    """Land whole-sentence ranges within ±tolerance of ``budget``.

    Section-by-section selection can overshoot or stop short of the budget by most of a
    unit. Like an editor, drop or sentence-trim the weakest units when long, add the
    best unused ones when short, and tighten speech padding to close the last gap.
    """
    lo, hi = budget - ctx.tolerance, budget + ctx.tolerance

    def raw(rs: list[tuple[Candidate, float, float]]) -> float:
        return sum(ctx.speech_length(c, s, e) for c, s, e in rs)

    def tight(rs: list[tuple[Candidate, float, float]]) -> float:
        return raw(rs) + len(rs) * pad * MIN_PAD_SCALE

    def fits(rs: list[tuple[Candidate, float, float]]) -> bool:
        full = raw(rs) + len(rs) * pad
        return lo <= full <= hi or (full > hi and tight(rs) <= hi)

    chosen = list(chosen)
    while len(chosen) > 1 and tight(chosen) > hi:
        over = tight(chosen) - budget
        weakest = sorted(chosen, key=lambda r: r[0].score)
        options: list[list[tuple[Candidate, float, float]]] = []
        for r in weakest:  # trim a long unit to whole sentences first: no line is lost
            c, s, e = r
            if len(c.sentences) > 1:
                ts, te = ctx.sentence_trim(c, ctx.speech_length(c, s, e) - over)
                if te - ts < e - s:
                    options.append([x if x is not r else (c, ts, te) for x in chosen])
        options += [[x for x in chosen if x is not r] for r in weakest]
        chosen = next((o for o in options if fits(o)), options[-len(weakest)])
    if raw(chosen) + len(chosen) * pad < lo:
        ids = {c.id for c, _, _ in chosen}
        for c in sorted(units, key=lambda c: -c.score):
            if raw(chosen) + len(chosen) * pad >= lo:
                break
            if c.id in ids or any(near_duplicate(c, o) for o, _, _ in chosen):
                continue
            room = hi - tight(chosen) - pad * MIN_PAD_SCALE
            start, end = c.source_start, c.source_end
            if ctx.speech_length(c) > room and len(c.sentences) > 1:
                start, end = ctx.sentence_trim(c, room)
            if ctx.speech_length(c, start, end) <= room + 1e-9:
                chosen.append((c, start, end))
                ids.add(c.id)
    full = raw(chosen) + len(chosen) * pad
    if full <= hi or not chosen or pad <= 0:
        return chosen, 1.0
    # Tighten padding to land inside the tolerance with a margin, not on its edge.
    want = max(budget + 0.5 * ctx.tolerance, tight(chosen))
    scale = float(np.clip((want - raw(chosen)) / (len(chosen) * pad), MIN_PAD_SCALE, 1.0))
    ctx.notes.append(f"speech: padding tightened to {scale:.0%} to fit the target")
    return chosen, scale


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


def tighten_pauses(ctx: PlanningContext, placements: list[Placement]) -> list[Placement]:
    """Split speech clips at pauses longer than the creator's maximum kept pause.

    Each long pause between two transcript segments is cut out, keeping the creator's
    lead-in/tail on either side, which leaves a jump cut inside the take (``cutaways``
    may cover it). Cuts land only in pauses between segments, never inside a word or a
    segment, and never leave a piece shorter than the minimum shot. Adds a plan note.
    """
    out: list[Placement] = []
    count, total = 0, 0.0
    methods: set[str] = set()
    for p in placements:
        cand = ctx.pool.by_id.get(p.candidate_id or "")
        if p.track != Track.V1 or cand is None or cand.kind != "speech":
            out.append(p)
            continue
        methods.add(ctx.speech_timing(p.media_asset_id).method)
        cut = ctx.tightening(p.media_asset_id, p.source_start, p.source_end)
        if not cut.removed:
            out.append(p)
            continue
        count += len(cut.removed)
        total += sum(r.duration for r in cut.removed) / p.speed
        for k, (start, end) in enumerate(cut.pieces):
            piece = dataclasses.replace(p, source_start=start, source_end=end,
                                        evidence=list(p.evidence))
            if k:
                gap = cut.removed[k - 1]
                piece.transition = PlanTransition()
                piece.rationale = (f"{p.rationale} (continues; {gap.duration:.1f}s of a "
                                   "long pause cut before it)")
            else:
                piece.transition = p.transition.model_copy()
            out.append(piece)
    ctx.notes.append(
        f"speech: pause tightening removed {count} pause(s) totalling {total:.1f}s; "
        f"max kept pause {ctx.max_pause:.2f}s [{ctx.max_pause_source}]"
        + (f"; speech timing from {', '.join(sorted(methods))}" if methods else ""))
    return out


def speech_backbone(ctx: PlanningContext, warnings: list[str], budget: float | None = None
                    ) -> list[Placement]:
    budget = ctx.target if budget is None else budget
    speech = [c for c in ctx.ranked if c.kind == "speech"]
    intro_len = 0.0
    # Only open with a picture/music intro when the creator's own edits do so.
    intro_ratio = ctx.stats.intro_speech_ratio
    wants_intro = ctx.driver == EditDriver.MIXED and intro_ratio is not None \
        and intro_ratio.value < 0.3
    if wants_intro and any(c.kind == "visual" for c in ctx.ranked):
        intro_len = float(np.clip(0.1 * ctx.target, 3.0, 15.0))
    ranges, pad_scale = select_speech_units(ctx, speech, budget - intro_len)
    ranges.sort(key=lambda r: r[0].order_key)
    body = tighten_pauses(ctx, _speech_placements(ctx, ranges, pad_scale=pad_scale))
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
    total = sum(ctx.speech_length(c) + pad for _, c in chosen)
    limit = ctx.target + ctx.tolerance
    pad_scale = 1.0
    if ctx.request.strict_duration and total > limit and pad > 0:
        # Tighten lead-ins/tails before giving up any line of the script.
        pad_scale = max(0.0, 1.0 - (total - limit) / (pad * len(chosen)))
        total = sum(ctx.speech_length(c) + pad * pad_scale for _, c in chosen)
        if pad_scale < 1.0:
            ctx.notes.append(f"script: speech padding tightened to {pad_scale:.0%} to fit")
    if ctx.request.strict_duration and total > limit:
        dropped = []
        for i, c in sorted(chosen, key=lambda t: t[1].score):
            if total <= ctx.target + ctx.tolerance:
                break
            chosen.remove((i, c))
            dropped.append(i + 1)
            total -= ctx.speech_length(c) + pad * pad_scale
        warnings.append(f"dropped script lines {sorted(dropped)} to fit the target duration; "
                        "use --no-strict-duration to keep every line")
    ctx.notes.append(f"script: {len(chosen)} lines assembled from best takes")
    ranges = [(c, c.source_start, c.source_end) for _, c in chosen]
    return tighten_pauses(ctx, _speech_placements(ctx, ranges, rationale_prefix="script line",
                                                  pad_scale=pad_scale))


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
            first = bisect.bisect_left(beats, t + ctx.min_shot - 1e-6)
            if first < len(beats):
                # Nearest allowed beat to ``target``: one of the two around it.
                k = max(first, bisect.bisect_left(beats, target))
                near = beats[max(first, k - 1):k + 1]
                snapped = min(near, key=lambda b: abs(b - target))
                length = snapped - t
        if t + length > end - ctx.min_shot:  # don't leave a sliver at the end
            length = end - t
        lengths.append(length)
        t += length
        i += 1
    return lengths


def _local_period(beats: list[float], t: float) -> float | None:
    k = bisect.bisect_left(beats, t)
    after = beats[k:k + 5]
    if len(after) < 2:
        return None
    return float(np.median(np.diff(after)))


class _Dedup:
    """Incremental near-duplicate filter over a fixed list of candidates.

    Each pick marks its near-duplicates once (vectorised version of ``near_duplicate``),
    so choosing from thousands of shots costs O(pool) per pick instead of comparing every
    candidate with every earlier pick for every slot.
    """

    def __init__(self, pool: list[Candidate]):
        self.pool = pool
        n = len(pool)
        self.blocked = np.zeros(n, dtype=bool)
        self.asset = np.array([c.media_asset_id for c in pool], dtype=object)
        self.start = np.array([c.source_start for c in pool], dtype=float)
        self.end = np.array([c.source_end for c in pool], dtype=float)
        self.speech = np.array([c.kind == "speech" for c in pool], dtype=bool)
        self.has_hash = np.array([bool(c.dhash) for c in pool], dtype=bool)
        # 64-bit hashes compare vectorised; any other size falls back to ``hamming``.
        self.wide = any(c.dhash and len(c.dhash) > 16 for c in pool)
        self.hash = np.array([int(c.dhash, 16) if c.dhash and not self.wide else 0
                              for c in pool], dtype=np.uint64)
        self.emb_idx = np.array([i for i, c in enumerate(pool) if c.embedding is not None],
                                dtype=int)
        self.emb = np.stack([pool[i].embedding for i in self.emb_idx]) \
            if self.emb_idx.size else None
        self._tokens: dict[int, set[str]] = {}

    def _jaccard(self, i: int, tokens: set[str]) -> float:
        other = self._tokens.get(i)
        if other is None:
            other = self._tokens[i] = set(tokenize(self.pool[i].text))
        return len(tokens & other) / len(tokens | other) if tokens and other else 0.0

    def pick(self, index: int) -> None:
        """Block ``pool[index]`` and every near-duplicate of it."""
        c = self.pool[index]
        same = self.asset == c.media_asset_id
        overlap = np.minimum(self.end, c.source_end) - np.maximum(self.start, c.source_start)
        dup = same & (overlap > 0.5 * np.minimum(self.end - self.start, c.duration))
        other = ~same
        # Two speech units from different files are duplicates only as alternate takes.
        both_speech = other & self.speech if c.kind == "speech" else np.zeros_like(other)
        visual = other & ~both_speech
        if c.kind == "speech" and both_speech.any():
            tokens = set(tokenize(c.text))
            for i in np.flatnonzero(both_speech & ~self.blocked):
                if self._jaccard(int(i), tokens) >= 0.7:
                    dup[i] = True
        if c.dhash:
            if self.wide:
                for i in np.flatnonzero(visual & self.has_hash):
                    if hamming(c.dhash, self.pool[i].dhash or "") <= 6:
                        dup[i] = True
            else:
                dist = np.bitwise_count(self.hash ^ np.uint64(int(c.dhash, 16)))
                dup |= visual & self.has_hash & (dist <= 6)
        if c.embedding is not None and self.emb is not None:
            close = self.emb @ c.embedding > 0.985
            dup[self.emb_idx] |= visual[self.emb_idx] & close
        dup[index] = True
        self.blocked |= dup


def _split_long_takes(pool: list[Candidate], piece: float, gap: float
                      ) -> tuple[list[Candidate], dict[str, str]]:
    """Split long visual candidates into ``piece``-second windows ``gap`` seconds apart.

    A long take (action camera, drone, locked-off camera, event recording) is one shot
    but holds many usable moments; as one candidate it could fill only one slot. The
    pieces keep the take's score and order, so selection rules apply to them unchanged.
    Returns the pool and a map from piece id to the original candidate id.
    """
    out: list[Candidate] = []
    parent: dict[str, str] = {}
    for c in pool:
        n = int((c.duration + gap) // (piece + gap)) if c.kind == "visual" else 1
        if n < 2:
            out.append(c)
            parent[c.id] = c.id
            continue
        size = (c.duration - (n - 1) * gap) / n
        for k in range(n):
            s = c.source_start + k * (size + gap)
            sub = dataclasses.replace(c, id=f"{c.id}~{k}", source_start=s, source_end=s + size,
                                      order_key=(c.order_key[0], c.order_key[1], s))
            out.append(sub)
            parent[sub.id] = c.id
    return out, parent


def _take_piece_length(ctx: PlanningContext, longest_slot: float) -> float:
    return 1.5 * max(longest_slot, 2 * ctx.min_shot)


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
    p90 = ctx.shot_dist.quantile(0.9)
    if ctx.max_shot:
        p90 = min(p90, ctx.max_shot)
    pool, parent = _split_long_takes(pool, _take_piece_length(ctx, p90), max(1.0, ctx.min_shot))
    index_of = {c.id: i for i, c in enumerate(pool)}  # pool keeps ranked (score) order
    dedup = _Dedup(pool)
    uses: dict[str, int] = {}
    ordered_mode = ctx.ordering in (Ordering.CHRONOLOGICAL, Ordering.SOURCE, Ordering.SCRIPT)
    ordered = sorted(pool, key=lambda c: c.order_key)
    rank_of = {c.id: i for i, c in enumerate(ordered)}
    active = list(range(len(pool)))  # unblocked pool indices, best score first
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
        shortest = min(slot, ctx.min_shot)

        def eligible(c: Candidate, shortest: float = shortest) -> bool:
            return not dedup.blocked[index_of[c.id]] and c.duration >= shortest

        choice = None
        if ordered_mode:
            # Leave enough later material for the slots still to fill, so picking a
            # strong shot never strands the rest of the sequence.
            still_needed = max(0, math.ceil((duration - t - slot) / max(ctx.shot_dist.median,
                                                                        ctx.min_shot)))
            max_rank = max(last_index + 1, len(ordered) - 1 - still_needed)
            hi = min(expected + window, max_rank)
            first: list[Candidate] = []  # the first few eligible later shots (fallback)
            nearby: list[Candidate] = []
            r = last_index + 1
            while r < len(ordered):
                if r > hi and (len(first) >= 3 or (first and r > max_rank)):
                    break
                if len(first) >= 3 and r < expected - window:
                    r = max(r + 1, math.ceil(expected - window))  # skip to the window
                    continue
                c = ordered[r]
                if eligible(c):
                    if len(first) < 3:
                        first.append(c)
                    if abs(r - expected) <= window and r <= max_rank:
                        nearby.append(c)
                r += 1
            if not nearby:
                nearby = [c for c in first if rank_of[c.id] <= max_rank] or first[:1]
            if nearby:
                fits = [c for c in nearby if c.duration >= slot]
                choice = max(fits or nearby, key=lambda c: c.score)
        else:
            # Best score first; among pieces of long takes prefer a take used least, so
            # one strong take does not fill the sequence on its own.
            best_fit: tuple[int, Candidate] | None = None
            best_any: tuple[int, Candidate] | None = None
            for k in active:
                c = pool[k]
                if not eligible(c):
                    continue
                u = uses.get(parent[c.id], 0)
                if best_any is None or u < best_any[0]:
                    best_any = (u, c)
                if c.duration >= slot and (best_fit is None or u < best_fit[0]):
                    best_fit = (u, c)
                    if u == 0:
                        break
            pick = best_fit or best_any
            choice = pick[1] if pick else None
        if choice is None:
            break
        length = slot
        if choice.duration < length:
            length = choice.duration
            if beats:
                lo_b = bisect.bisect_left(beats, t + ctx.min_shot)
                hi_b = bisect.bisect_right(beats, t + choice.duration)
                if hi_b > lo_b:
                    length = beats[hi_b - 1] - t
        start, end = ctx.pool.best_window(choice, length, ctx.offset_prior)
        dedup.pick(index_of[choice.id])
        active = [k for k in active if not dedup.blocked[k]]
        source_id = parent[choice.id]
        uses[source_id] = uses.get(source_id, 0) + 1
        last_index = max(last_index, rank_of[choice.id])
        k = bisect.bisect_left(beats, t + length - 0.02)
        beat_note = " (cut on beat)" if k < len(beats) and abs(beats[k] - (t + length)) < 0.02 \
            else ""
        out.append(Placement(
            media_asset_id=choice.media_asset_id, source_start=start, source_end=end,
            candidate_id=source_id, shot_id=choice.shot_id,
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
    """B-roll over speech: cover jump cuts and add cutaways at the creator's rate.

    Positions come from the compiled V1 layout (crossfade overlaps included), so call
    this after transitions are set.
    """
    layout = v1_layout(placements)
    v1 = [p for p, _, _ in layout]
    program = program_length(placements)
    count = int(round(ctx.overlays_per_minute * program / 60.0))
    on_v1 = {p.candidate_id for p in v1}
    broll = [c for c in ctx.ranked if c.kind == "visual" and c.id not in on_v1]
    if count <= 0 or not broll or program < 4.0:
        return []
    broll, parent = _split_long_takes(
        broll, _take_piece_length(ctx, min(6.0, ctx.overlay_dist.quantile(0.9))), 1.0)
    bounds = [(start_b, a, b) for (a, _, _), (b, start_b, _) in itertools.pairwise(layout)]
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
    dedup = _Dedup(broll)
    base = np.array([0.6 * c.score for c in broll])
    too_short = np.array([c.duration < 1.0 for c in broll], dtype=bool)
    out: list[Placement] = []
    taken: list[tuple[float, float]] = []
    for (t, near), q in zip(points, qs, strict=False):
        length = float(np.clip(ctx.overlay_dist.quantile(q), 1.0, 6.0))
        start = float(np.clip(t - 0.4 * length, 0.5, max(0.5, program - length - 0.5)))
        end = start + length
        if any(start < b + 0.5 and end > a - 0.5 for a, b in taken):
            continue
        spoken = _speech_at(ctx, layout, t)
        score = base.copy()
        if index and spoken:
            score += 0.4 * np.asarray(index.normalized_scores(spoken), dtype=float)
        score[dedup.blocked | too_short] = -math.inf
        k = int(np.argmax(score))
        if not math.isfinite(score[k]):
            break
        best = broll[k]
        length = min(length, best.duration)
        s, e = ctx.pool.best_window(best, length, ctx.offset_prior)
        dedup.pick(k)
        taken.append((start, start + length))
        why = "covers a jump cut" if near is not None and ctx.cover_jump_cuts else "cutaway"
        out.append(Placement(
            media_asset_id=best.media_asset_id, source_start=s, source_end=e, track=Track.V2,
            timeline_start=start, candidate_id=parent[best.id], shot_id=best.shot_id,
            use_source_audio=False,
            rationale=f"{why}: {best.filename} — {best.explanation}",
            evidence=best.evidence, score=best.score,
        ))
    return out


def _speech_at(ctx: PlanningContext, layout: list[tuple[Placement, float, PlanTransition]],
               t: float) -> str:
    """Transcript text of the primary clip playing around program time ``t``."""
    for p, start, _ in layout:
        if start <= t < start + p.duration + 1e-6:
            cand = ctx.pool.by_id.get(p.candidate_id or "")
            return cand.text if cand else ""
    return ""


# ---------------------------------------------------------------------- transitions, music


def _extend_into_handles(ctx: PlanningContext, placements: list[Placement]) -> None:
    """Give crossfaded picture clips the overlap back from their own shot.

    A crossfade starts the incoming clip early by its overlap, which shortens the program
    and moves every later cut. Starting that clip earlier in its source by the same
    amount (or ending it later when the shot has no room before) keeps the program
    length and every planned cut point, e.g. cuts on the beat. Speech clips are left
    alone: extending them could pull in neighbouring words.
    """
    v1 = [p for p in placements if p.track == Track.V1]
    given: dict[int, float] = {}
    for _ in range(2):  # an overlap capped by a short clip grows once the clip grows
        for p, _, trans in v1_layout(v1):
            if trans.type != "crossfade":
                continue
            need = trans.duration_seconds - given.get(id(p), 0.0)
            cand = ctx.pool.by_id.get(p.candidate_id or "")
            if need <= 1e-6 or cand is None or cand.kind != "visual":
                continue
            others = [q for q in v1 if q is not p and q.media_asset_id == p.media_asset_id]
            floor = max([cand.source_start] + [q.source_end for q in others
                                               if q.source_end <= p.source_start + 1e-6])
            ceiling = min([cand.source_end] + [q.source_start for q in others
                                               if q.source_start >= p.source_end - 1e-6])
            head = min(need * p.speed, max(0.0, p.source_start - floor))
            tail = min(need * p.speed - head, max(0.0, ceiling - p.source_end))
            p.source_start -= head
            p.source_end += tail
            given[id(p)] = given.get(id(p), 0.0) + (head + tail) / p.speed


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
