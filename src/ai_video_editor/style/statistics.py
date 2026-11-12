"""Descriptive statistics of a creator's edits.

Everything is computed from the creator's own reference data. Each statistic records
its sample count, number of timelines and provenance (editor timeline vs. rendered
video), and receives a confidence from ``confidence_for``.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ai_video_editor.analysis.speech_pauses import MIN_PAUSE, SpeechTiming, speech_timing
from ai_video_editor.domain.common import Provenance
from ai_video_editor.domain.models import (
    AssetStatus,
    AudioFeatures,
    EditDecision,
    MediaAsset,
    MediaRole,
    Project,
    ReferenceTimeline,
    Shot,
    TrackKind,
    Transcript,
    TransitionType,
)
from ai_video_editor.domain.profile import (
    BeatAlignment,
    Distribution,
    DistStat,
    EditDriver,
    Ordering,
    PacingBin,
    ProfileStatistics,
    Stat,
    confidence_for,
)
from ai_video_editor.workspace import Workspace

MIN_MAPPING = 0.5
BEAT_TOLERANCE = 0.08
SECTION_BOUNDS = (0.1, 0.9)
PACING_BINS = 5


@dataclass
class TimelineContext:
    timeline: ReferenceTimeline
    project: Project
    decisions: list[EditDecision]
    assets: dict[str, MediaAsset] = field(default_factory=dict)
    transcripts: dict[str, Transcript] = field(default_factory=dict)
    audio: dict[str, AudioFeatures] = field(default_factory=dict)
    shots: dict[str, list[Shot]] = field(default_factory=dict)
    footage_seconds: float = 0.0
    _timings: dict[str, SpeechTiming] = field(default_factory=dict, repr=False)

    @property
    def v1(self) -> list[EditDecision]:
        return sorted(
            (d for d in self.decisions if d.track_kind == TrackKind.VIDEO and d.track_index == 1),
            key=lambda d: d.timeline_start_seconds,
        )

    @property
    def overlays(self) -> list[EditDecision]:
        return sorted(
            (d for d in self.decisions if d.track_kind == TrackKind.VIDEO and d.track_index >= 2
             and not (d.mapping_method or "").startswith("generator")),
            key=lambda d: d.timeline_start_seconds,
        )

    @property
    def audio_decisions(self) -> list[EditDecision]:
        return [d for d in self.decisions if d.track_kind == TrackKind.AUDIO]

    @property
    def program_duration(self) -> float:
        v1 = self.v1
        if v1:
            return max(d.timeline_end_seconds for d in v1)
        return float(self.timeline.duration_seconds or 0.0)

    def mapped(self, d: EditDecision) -> MediaAsset | None:
        if d.media_asset_id is None or d.mapping_confidence < MIN_MAPPING:
            return None
        return self.assets.get(d.media_asset_id)

    def speech_seconds(self, d: EditDecision) -> float | None:
        """Speech inside a decision's source range, in timeline seconds; None if unknown."""
        asset = self.mapped(d)
        if asset is None or not asset.stage_complete("transcript"):
            return None
        tr = self.transcripts.get(asset.id)
        if tr is None:
            return None
        return tr.speech_seconds_between(d.source_start_seconds, d.source_end_seconds) / d.speed

    def timing(self, d: EditDecision) -> SpeechTiming | None:
        """Spoken spans of a decision's (transcribed) source asset; None if unknown."""
        asset = self.mapped(d)
        if asset is None or not asset.stage_complete("transcript"):
            return None
        if asset.id not in self._timings:
            self._timings[asset.id] = speech_timing(self.transcripts.get(asset.id),
                                                    self.audio.get(asset.id))
        return self._timings[asset.id]


def load_context(ws: Workspace, timeline: ReferenceTimeline) -> TimelineContext:
    project = ws.repo.get(Project, timeline.project_id)
    decisions = ws.repo.list(EditDecision, reference_timeline_id=timeline.id)
    asset_ids = {d.media_asset_id for d in decisions if d.media_asset_id}
    footage = 0.0
    if project.footage_complete:
        # Unused footage is meaningful only when the whole footage set is catalogued.
        project_footage = [
            a for a in ws.repo.list(MediaAsset, project_id=project.id)
            if a.role == MediaRole.FOOTAGE and a.status == AssetStatus.OK
        ]
        footage = sum(a.duration_seconds or 0.0 for a in project_footage)
        asset_ids |= {a.id for a in project_footage}
    ids = sorted(asset_ids)
    assets = {a.id: a for a in ws.repo.list(MediaAsset, id=ids)}
    transcripts = {t.media_asset_id: t for t in ws.repo.list(Transcript, media_asset_id=ids)}
    audio = {f.media_asset_id: f for f in ws.repo.list(AudioFeatures, media_asset_id=ids)}
    shots: dict[str, list[Shot]] = {}
    for shot in ws.repo.list(Shot, media_asset_id=ids):
        shots.setdefault(shot.media_asset_id, []).append(shot)
    return TimelineContext(timeline, project, decisions, assets, transcripts, audio, shots,
                           footage)


# ------------------------------------------------------------------------------ helpers


def _dist(values: list[float], sources: int, prov: Provenance, note: str | None = None
          ) -> DistStat | None:
    dist = Distribution.from_values(values)
    if dist is None:
        return None
    return DistStat(distribution=dist, sources=sources, provenance=prov,
                    confidence=confidence_for(dist.n, sources), note=note)


def _stat(values: list[float], sources: int, prov: Provenance, *, n: int | None = None,
          note: str | None = None) -> Stat | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    count = n if n is not None else arr.size
    ci_low = ci_high = None
    if arr.size >= 3:
        rng = np.random.default_rng(0)
        boots = rng.choice(arr, size=(500, arr.size), replace=True).mean(axis=1)
        ci_low, ci_high = (float(x) for x in np.percentile(boots, [5, 95]))
    return Stat(value=float(arr.mean()), n=count, sources=sources, provenance=prov,
                confidence=confidence_for(count, sources), ci_low=ci_low, ci_high=ci_high,
                note=note)


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total, cur_start, cur_end = 0.0, None, None
    for a, b in sorted(intervals):
        if cur_end is None or a > cur_end:
            if cur_end is not None and cur_start is not None:
                total += cur_end - cur_start
            cur_start, cur_end = a, b
        else:
            cur_end = max(cur_end, b)
    if cur_end is not None and cur_start is not None:
        total += cur_end - cur_start
    return total


def _tied_pairs(*keys: np.ndarray) -> int:
    _, counts = np.unique(np.stack(keys, axis=1), axis=0, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


def kendall_tau(order_a: list[float], order_b: list[float]) -> float | None:
    """(concordant - discordant) / (concordant + discordant); pairs tied on either side
    count as neither. O(n log n): n x n sign matrices do not fit for long timelines."""
    a, b = np.asarray(order_a, dtype=float), np.asarray(order_b, dtype=float)
    n = a.size
    if n < 3:
        return None
    total = n * (n - 1) // 2 - _tied_pairs(a) - _tied_pairs(b) + _tied_pairs(a, b)
    if total <= 0:
        return None
    # Sorted by (a, b), a discordant pair is a strict inversion of b; count with a
    # Fenwick tree over b's ranks.
    order = np.lexsort((b, a))
    ranks = np.unique(b, return_inverse=True)[1][order] + 1
    tree = [0] * (n + 1)  # ranks are 1..n at most
    discordant = 0
    for seen, r in enumerate(ranks.tolist()):
        not_above, i = 0, r
        while i > 0:
            not_above += tree[i]
            i -= i & -i
        discordant += seen - not_above
        i = r
        while i < len(tree):
            tree[i] += 1
            i += i & -i
    concordant = total - discordant
    return (concordant - discordant) / total


def nearest_distance(points: np.ndarray, sorted_ref: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest value of a sorted, non-empty array."""
    idx = np.searchsorted(sorted_ref, points)
    left = sorted_ref[np.clip(idx - 1, 0, sorted_ref.size - 1)]
    right = sorted_ref[np.clip(idx, 0, sorted_ref.size - 1)]
    return np.minimum(np.abs(points - left), np.abs(points - right))


def section_of(position: float) -> str:
    if position < SECTION_BOUNDS[0]:
        return "intro"
    if position > SECTION_BOUNDS[1]:
        return "outro"
    return "body"


def capture_key(asset: MediaAsset, use_time: bool) -> tuple[float, str]:
    ts = asset.creation_time.timestamp() if (use_time and asset.creation_time) else 0.0
    return ts, asset.filename.lower()


def music_beats_on_timeline(ctx: TimelineContext) -> tuple[list[float], list[tuple[float, float]]]:
    """Beat times projected onto the timeline, and the timeline ranges covered by music."""
    beats: list[float] = []
    covered: list[tuple[float, float]] = []
    if ctx.timeline.provenance == Provenance.RENDERED_OUTPUT:
        render = ctx.assets.get(ctx.timeline.render_asset_id or "")
        features = ctx.audio.get(render.id) if render else None
        if features and features.beat_times:
            beats = sorted(features.beat_times)  # nearest_distance needs sorted beats
            covered = [(0.0, ctx.program_duration)]
        return beats, covered
    for d in ctx.audio_decisions:
        asset = ctx.mapped(d)
        if asset is None or asset.has_video or asset.role != MediaRole.MUSIC:
            continue
        features = ctx.audio.get(asset.id)
        covered.append((d.timeline_start_seconds, d.timeline_end_seconds))
        if not features:
            continue
        for b in features.beat_times:
            if d.source_start_seconds <= b <= d.source_end_seconds:
                beats.append(d.timeline_start_seconds + (b - d.source_start_seconds) / d.speed)
    return sorted(beats), covered


def has_music(ctx: TimelineContext) -> bool | None:
    if ctx.timeline.provenance == Provenance.RENDERED_OUTPUT:
        return None  # a mixed render cannot tell music from other sound
    p = ctx.program_duration
    if p <= 0:
        return None
    _, covered = music_beats_on_timeline(ctx)
    return _union_length(covered) >= 0.5 * p


# ------------------------------------------------------------------------------ main


def compute_statistics(ctxs: list[TimelineContext], prov: Provenance) -> ProfileStatistics:
    stats = ProfileStatistics()
    if not ctxs:
        return stats
    n_tl = len(ctxs)
    if prov == Provenance.TIMELINE:
        stats.timelines_analyzed = n_tl
    else:
        stats.rendered_references_analyzed = n_tl

    durations = [c.program_duration for c in ctxs if c.program_duration > 0]
    stats.program_duration = _dist(durations, n_tl, prov)

    shot_durs: list[float] = []
    by_section: dict[str, list[float]] = {"intro": [], "body": [], "outro": []}
    bins: list[list[float]] = [[] for _ in range(PACING_BINS)]
    trans_counts: Counter[str] = Counter()
    trans_durs: dict[str, list[float]] = {}
    n_cuts = 0
    fade_in, fade_out = [], []
    speed_flags: list[float] = []
    overlay_durs: list[float] = []
    overlay_cov: list[float] = []
    overlay_rate: list[float] = []
    effects: Counter[str] = Counter()
    for ctx in ctxs:
        p = ctx.program_duration
        v1 = ctx.v1
        if p <= 0 or not v1:
            continue
        for d in v1:
            dur = d.timeline_duration
            if dur < 0.04:
                continue
            shot_durs.append(dur)
            mid = (d.timeline_start_seconds + d.timeline_end_seconds) / 2 / p
            by_section[section_of(mid)].append(dur)
            bins[min(PACING_BINS - 1, int(mid * PACING_BINS))].append(dur)
        for d in v1[1:]:
            kind = d.transition_in.type.value if d.transition_in else TransitionType.CUT.value
            trans_counts[kind] += 1
            if d.transition_in and d.transition_in.duration_seconds > 0:
                trans_durs.setdefault(kind, []).append(d.transition_in.duration_seconds)
            n_cuts += 1
        if prov == Provenance.TIMELINE:
            first, last = v1[0], v1[-1]
            fade_in.append(float(bool(first.transition_in
                                      and first.transition_in.type == TransitionType.FADE_IN)))
            fade_out.append(float(bool(last.transition_out
                                       and last.transition_out.type == TransitionType.FADE_OUT)))
            video = [d for d in ctx.decisions if d.track_kind == TrackKind.VIDEO]
            speed_flags += [float(abs(d.speed - 1.0) > 0.01) for d in video]
            overlays = ctx.overlays
            overlay_durs += [d.timeline_duration for d in overlays]
            overlay_cov.append(
                _union_length([(d.timeline_start_seconds, d.timeline_end_seconds)
                               for d in overlays]) / p)
            overlay_rate.append(len(overlays) / (p / 60.0))
            for d in ctx.decisions:
                for e in d.effects:
                    effects[e.name] += 1
                if (d.mapping_method or "").startswith("generator"):
                    effects[d.mapping_method or "generator"] += 1

    stats.shot_duration = _dist(shot_durs, n_tl, prov)
    stats.shot_duration_by_section = {
        k: s for k, v in by_section.items() if (s := _dist(v, n_tl, prov)) is not None
    }
    stats.pacing_curve = [
        PacingBin(position_start=i / PACING_BINS, position_end=(i + 1) / PACING_BINS,
                  median_shot_seconds=float(np.median(v)), n=len(v))
        for i, v in enumerate(bins) if v
    ]
    if n_cuts:
        for kind, count in trans_counts.items():
            stats.transition_rates[kind] = Stat(
                value=count / n_cuts, n=n_cuts, sources=n_tl, provenance=prov,
                confidence=confidence_for(n_cuts, n_tl),
                note=None if prov == Provenance.TIMELINE else "dissolves are hard to detect "
                "in renders; transition rates from rendered video are unreliable",
            )
        for kind, values in trans_durs.items():
            stats.transition_durations[kind] = Stat(
                value=float(np.median(values)), n=len(values), sources=n_tl, provenance=prov,
                confidence=confidence_for(len(values), n_tl))
    if prov == Provenance.TIMELINE:
        stats.starts_with_fade_in = _stat(fade_in, n_tl, prov)
        stats.ends_with_fade_out = _stat(fade_out, n_tl, prov)
        stats.speed_change_rate = _stat(speed_flags, n_tl, prov)
        stats.overlay_duration = _dist(overlay_durs, n_tl, prov)
        stats.overlay_coverage = _stat(overlay_cov, n_tl, prov)
        stats.overlays_per_minute = _stat(overlay_rate, n_tl, prov)
        stats.effects_seen = dict(effects)
        stats.video_track_count = _stat(
            [float(c.timeline.video_track_count) for c in ctxs], n_tl, prov)
        stats.audio_track_count = _stat(
            [float(c.timeline.audio_track_count) for c in ctxs], n_tl, prov)

    _speech_stats(stats, ctxs, prov)
    _music_stats(stats, ctxs, prov)
    if prov == Provenance.TIMELINE:
        _order_stats(stats, ctxs, prov)
        _pause_stats(stats, ctxs, prov)
    infer_driver(stats)
    infer_ordering(stats)
    return stats


def _speech_stats(stats: ProfileStatistics, ctxs: list[TimelineContext], prov: Provenance
                  ) -> None:
    coverage: list[float] = []
    intro: list[float] = []
    pre: list[float] = []
    post: list[float] = []
    for ctx in ctxs:
        p = ctx.program_duration
        known = speech = 0.0
        intro_known = intro_speech = 0.0
        for d in ctx.v1:
            s = ctx.speech_seconds(d)
            if s is None:
                continue
            known += d.timeline_duration
            speech += s
            if (d.timeline_start_seconds + d.timeline_end_seconds) / 2 < SECTION_BOUNDS[0] * p:
                intro_known += d.timeline_duration
                intro_speech += s
            if prov == Provenance.TIMELINE and s >= 0.3 * d.timeline_duration:
                _padding(ctx, d, pre, post)
        if p > 0 and known >= 0.7 * p:
            coverage.append(min(1.0, speech / known))
            if intro_known > 0:
                intro.append(min(1.0, intro_speech / intro_known))
    sources = len(coverage)
    if coverage:
        stats.speech_coverage = _stat(coverage, sources, prov)
    if intro:
        stats.intro_speech_ratio = _stat(intro, len(intro), prov)
    stats.speech_padding_pre = _dist(pre, len(ctxs), prov)
    stats.speech_padding_post = _dist(post, len(ctxs), prov)


def _padding(ctx: TimelineContext, d: EditDecision, pre: list[float], post: list[float]) -> None:
    asset = ctx.mapped(d)
    tr = ctx.transcripts.get(asset.id) if asset else None
    if tr is None:
        return
    inside = [s for s in tr.segments
              if s.end > d.source_start_seconds and s.start < d.source_end_seconds]
    if not inside:
        return
    first = min(s.start for s in inside)
    last = max(s.end for s in inside)
    lead = first - d.source_start_seconds
    tail = d.source_end_seconds - last
    if -0.5 <= lead <= 3.0:
        pre.append(lead)
    if -0.5 <= tail <= 3.0:
        post.append(tail)


# A jump cut counts as removing a pause only when it removed at least this much silence.
MIN_REMOVED_PAUSE = 0.1
# Bounds for the inferred longest kept pause.
MAX_KEPT_PAUSE_RANGE = (0.25, 3.0)


def _pause_stats(stats: ProfileStatistics, ctxs: list[TimelineContext], prov: Provenance
                 ) -> None:
    """Pauses the creator kept inside speech clips and pauses they cut out of a take.

    Kept: gaps of at least ``MIN_PAUSE`` between spoken spans that both lie inside one
    V1 clip. Removed: consecutive V1 clips from the same take whose skipped source range
    holds no speech; the original length of that pause is recorded. Both in timeline
    seconds (divided by clip speed).
    """
    kept: list[float] = []
    removed: list[float] = []
    methods: set[str] = set()
    sources = 0
    for ctx in ctxs:
        before = len(kept) + len(removed)
        v1 = ctx.v1
        for d in v1:
            timing = ctx.timing(d)
            if timing is None:
                continue
            pauses = [p for p in timing.pauses(d.source_start_seconds, d.source_end_seconds)
                      if p.start > d.source_start_seconds and p.end < d.source_end_seconds]
            kept += [p.duration / d.speed for p in pauses]
            if pauses:
                methods.add(timing.method)
        for a, b in itertools.pairwise(v1):
            if a.media_asset_id != b.media_asset_id or a.speed != b.speed:
                continue
            skipped = b.source_start_seconds - a.source_end_seconds
            timing = ctx.timing(a)
            if timing is None or not MIN_REMOVED_PAUSE <= skipped < 30.0:
                continue
            pause = timing.pause_containing(a.source_end_seconds, b.source_start_seconds)
            if pause is not None and pause.duration >= MIN_PAUSE:
                removed.append(pause.duration / a.speed)
                methods.add(timing.method)
        if len(kept) + len(removed) > before:
            sources += 1
    if not sources:
        return
    how = f"speech timing from {', '.join(sorted(methods))}"
    stats.kept_pause = _dist(kept, sources, prov, note=how)
    stats.removed_pause = _dist(removed, sources, prov, note=how)
    inferred = infer_max_kept_pause(kept, removed)
    if inferred is not None:
        value, errors = inferred
        lo, hi = MAX_KEPT_PAUSE_RANGE
        n = len(kept) + len(removed)
        stats.max_kept_pause = Stat(
            value=float(np.clip(value, lo, hi)), n=n, sources=sources, provenance=prov,
            confidence=confidence_for(n, sources),
            note=f"longest pause kept: threshold separating {len(kept)} kept from "
                 f"{len(removed)} removed pauses ({errors} on the wrong side); {how}")


def infer_max_kept_pause(kept: list[float], removed: list[float]) -> tuple[float, int] | None:
    """Threshold ``t`` that best separates kept pauses (<= t) from removed ones (> t).

    Candidates are each kept pause and just below each removed pause; the one with the
    fewest pauses on the wrong side wins. Ties go to the shorter threshold: the longest
    pause the creator was seen keeping, not an extrapolation towards the pauses they cut.
    Returns the threshold and its error count.
    """
    if not kept and not removed:
        return None
    k = np.sort(np.asarray(kept, dtype=float))
    r = np.sort(np.asarray(removed, dtype=float))
    candidates = sorted(set(k.tolist()) | {x * 0.999 for x in r.tolist()})
    best: tuple[int, float] | None = None
    for t in candidates:
        errors = int(k.size - np.searchsorted(k, t, side="right")
                     + np.searchsorted(r, t, side="right"))
        if best is None or errors < best[0]:  # ascending t: ties keep the shorter
            best = (errors, t)
    assert best is not None
    return best[1], best[0]


def _music_stats(stats: ProfileStatistics, ctxs: list[TimelineContext], prov: Provenance
                 ) -> None:
    presence = [float(m) for c in ctxs if (m := has_music(c)) is not None]
    if presence:
        stats.music_presence = _stat(presence, len(presence), prov)
    aligned = cuts_total = 0
    chance_weighted = 0.0
    sources = 0
    beats_per_shot: list[float] = []
    rng = np.random.default_rng(0)
    for ctx in ctxs:
        beats, covered = music_beats_on_timeline(ctx)
        if len(beats) < 4:
            continue
        beat_arr = np.asarray(beats)
        period = float(np.median(np.diff(beat_arr)))
        cuts = [d.timeline_start_seconds for d in ctx.v1[1:]
                if any(a <= d.timeline_start_seconds <= b for a, b in covered)]
        if not cuts:
            continue
        sources += 1
        dist = nearest_distance(np.asarray(cuts), beat_arr)  # beats are sorted
        aligned += int((dist <= BEAT_TOLERANCE).sum())
        cuts_total += len(cuts)
        lo = min(a for a, _ in covered)
        hi = max(b for _, b in covered)
        samples = rng.uniform(lo, hi, 4000)
        sample_dist = nearest_distance(samples, beat_arr)
        chance_weighted += float((sample_dist <= BEAT_TOLERANCE).mean()) * len(cuts)
        for d in ctx.v1:
            if any(a <= d.timeline_start_seconds and d.timeline_end_seconds <= b
                   for a, b in covered) and period > 0:
                beats_per_shot.append(d.timeline_duration / period)
    if cuts_total:
        chance = chance_weighted / cuts_total
        frac = aligned / cuts_total
        stats.beat_alignment = BeatAlignment(
            aligned_fraction=frac, chance_fraction=chance,
            lift=frac / chance if chance > 0 else math.inf,
            tolerance_seconds=BEAT_TOLERANCE, n_cuts=cuts_total, sources=sources,
            provenance=prov, confidence=confidence_for(cuts_total, sources),
        )
        stats.beats_per_shot = _dist(beats_per_shot, sources, prov)


def _order_stats(stats: ProfileStatistics, ctxs: list[TimelineContext], prov: Provenance
                 ) -> None:
    taus: list[float] = []
    jumps: list[float] = []
    covered_jumps: list[float] = []
    selectivity: list[float] = []
    for ctx in ctxs:
        overlay_ranges = [(d.timeline_start_seconds, d.timeline_end_seconds)
                          for d in ctx.overlays]
        v1 = [d for d in ctx.v1 if ctx.mapped(d) is not None]
        assets = [ctx.assets[d.media_asset_id] for d in v1 if d.media_asset_id]
        use_time = bool(assets) and all(a.creation_time for a in assets)
        keys = sorted({(capture_key(a, use_time), d.source_start_seconds, i)
                       for i, (a, d) in enumerate(zip(assets, v1, strict=True))})
        rank = {k[2]: r for r, k in enumerate(keys)}
        tau = kendall_tau(list(range(len(v1))), [rank[i] for i in range(len(v1))])
        if tau is not None:
            taus.append(tau)
        pairs = jump = covered = 0
        for a, b in itertools.pairwise(v1):
            pairs += 1
            if (a.media_asset_id == b.media_asset_id
                    and b.source_start_seconds >= a.source_end_seconds - 0.05
                    and b.source_start_seconds - a.source_end_seconds < 30.0):
                jump += 1
                t = b.timeline_start_seconds
                covered += any(lo < t < hi for lo, hi in overlay_ranges)
        if pairs:
            jumps.append(jump / pairs)
        if jump:
            covered_jumps.append(covered / jump)
        if ctx.footage_seconds > 0:
            used = sum(d.source_duration for d in ctx.decisions
                       if d.track_kind == TrackKind.VIDEO and (m := ctx.mapped(d)) is not None
                       and m.role == MediaRole.FOOTAGE)
            selectivity.append(min(1.0, used / ctx.footage_seconds))
    stats.chronology = _stat(taus, len(taus), prov,
                             note="Kendall tau of timeline order vs capture order")
    stats.jump_cut_rate = _stat(jumps, len(jumps), prov)
    stats.jump_cut_cover_rate = _stat(covered_jumps, len(covered_jumps), prov,
                                      note="share of jump cuts covered by a cutaway")
    stats.source_selectivity = _stat(selectivity, len(selectivity), prov,
                                     note="share of available footage used")


def infer_driver(stats: ProfileStatistics) -> None:
    speech = stats.speech_coverage.value if stats.speech_coverage else None
    music = stats.music_presence.value if stats.music_presence else None
    lift = stats.beat_alignment.lift if stats.beat_alignment else None
    intro = stats.intro_speech_ratio.value if stats.intro_speech_ratio else None
    parts = [f"speech coverage={speech:.2f}" if speech is not None else "speech coverage unknown",
             f"music presence={music:.2f}" if music is not None else "music presence unknown",
             f"beat lift={lift:.2f}" if lift is not None else "beat alignment unknown"]
    driver: EditDriver | None = None
    if speech is not None and speech >= 0.5:
        driver = EditDriver.MIXED if (music or 0) >= 0.5 and (intro is not None and intro < 0.3) \
            else EditDriver.SPEECH
    elif music is not None and music >= 0.5:
        driver = EditDriver.MUSIC if lift is None or lift >= 1.3 else EditDriver.VISUAL
    elif lift is not None and lift >= 1.5:
        driver = EditDriver.MUSIC
    elif speech is not None:
        driver = EditDriver.VISUAL
    stats.inferred_driver = driver
    stats.driver_evidence = "; ".join(parts)


def infer_ordering(stats: ProfileStatistics) -> None:
    if stats.chronology is None:
        stats.inferred_ordering = None
        stats.ordering_evidence = "no mapped reference timelines with capture order"
        return
    tau = stats.chronology.value
    stats.inferred_ordering = Ordering.CHRONOLOGICAL if tau >= 0.5 else Ordering.FREE
    stats.ordering_evidence = f"mean Kendall tau {tau:.2f} over {stats.chronology.n} timelines"


def merge_statistics(primary: ProfileStatistics, fallback: ProfileStatistics) -> ProfileStatistics:
    """Prefer timeline-derived values; fill gaps from rendered-output values."""
    merged = primary.model_copy(deep=True)
    for name in ProfileStatistics.model_fields:
        value = getattr(merged, name)
        if value in (None, {}, []) and getattr(fallback, name) not in (None, {}, []):
            setattr(merged, name, getattr(fallback, name))
    merged.timelines_analyzed = primary.timelines_analyzed
    merged.rendered_references_analyzed = fallback.rendered_references_analyzed
    if primary.inferred_driver is None:
        merged.inferred_driver = fallback.inferred_driver
        merged.driver_evidence = fallback.driver_evidence
    return merged
