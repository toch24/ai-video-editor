"""Resolve everything a planner needs, recording where each value came from.

Precedence for every setting: the request, then the profile's explicit preferences,
then measured profile statistics (with feedback adjustments), then labelled defaults.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ai_video_editor.analysis.speech_pauses import SpeechTiming, Tightening, speech_timing, tighten
from ai_video_editor.domain.common import Provenance
from ai_video_editor.domain.models import (
    AudioFeatures,
    EditExample,
    FeedbackEvent,
    FeedbackType,
    MediaAsset,
    MediaRole,
    Project,
)
from ai_video_editor.domain.plan import CaptionSettings, EditPlan, OutputSettings
from ai_video_editor.domain.profile import (
    EVAL_PROFILE_PREFIX,
    Confidence,
    CreatorProfile,
    Distribution,
    EditDriver,
    ExplicitPreferences,
    Ordering,
    PreferenceAdjustments,
    ProfileStatistics,
)
from ai_video_editor.errors import EditorError
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.retrieval.candidates import Candidate, CandidatePool, Ranker, load_examples
from ai_video_editor.style import defaults
from ai_video_editor.style.profile_builder import latest_profile
from ai_video_editor.workspace import Workspace


@dataclass
class MusicTrack:
    asset: MediaAsset
    features: AudioFeatures | None

    @property
    def duration(self) -> float:
        return self.asset.duration_seconds or 0.0


def parse_aspect(text: str) -> float:
    a, _, b = text.replace("/", ":").partition(":")
    try:
        value = float(a) / float(b) if b else float(a)
    except (ValueError, ZeroDivisionError) as exc:
        raise EditorError(f"invalid aspect ratio '{text}' (use e.g. 16:9)") from exc
    if not 0.2 <= value <= 5:
        raise EditorError(f"unsupported aspect ratio '{text}'")
    return value


# Longest pause kept inside speech when neither the creator's edits nor an explicit
# preference say otherwise. Labelled ``default`` wherever it is used.
DEFAULT_MAX_KEPT_PAUSE = 0.8
MAX_KEPT_PAUSE_BOUNDS = (0.2, 5.0)


def _even(x: float) -> int:
    return max(16, int(round(x / 2)) * 2)


REJECTED_PENALTY = 0.3
# A visual candidate keeping at least this much un-rejected material is not penalised
# as a whole (a long take); best_window avoids the rejected window instead.
REJECT_KEEP_REMAINDER = 10.0
_NEGATIVE = (FeedbackType.REJECT, FeedbackType.REPLACE)  # REPLACE: the replaced-out clip
_POSITIVE = (FeedbackType.KEEP, FeedbackType.ADD, FeedbackType.TRIM, FeedbackType.REPLACE)


def penalise_rejected(ws: Workspace, project: Project, ranked: list[Candidate]) -> int:
    """Down-weight candidates the user removed from earlier plans of this project.

    A candidate matches a rejected clip by the same asset with an overlapping source
    range. Candidate ids are not enough on their own: speech ids are positional and shift
    when a transcript is redone. A later keep/add of the same material lifts the penalty.
    Scores are multiplied (not zeroed) so the planner can still use the material when
    nothing better exists. A long visual take keeps its score and only records the
    rejected window, so the rest of it stays usable. Sorts ``ranked`` in place and returns
    how many were penalised.
    """
    plan_ids = [p.id for p in ws.repo.list(EditPlan, project_id=project.id)]
    events = sorted(ws.repo.list(FeedbackEvent, edit_plan_id=plan_ids),
                    key=lambda e: e.created_at)
    latest: dict[tuple[str, float, float], bool] = {}  # material -> rejected?
    for e in events:
        decisions = []
        if e.event_type in _NEGATIVE and e.original_decision:
            decisions.append((e.original_decision, True))
        if e.event_type in _POSITIVE and e.revised_decision:
            decisions.append((e.revised_decision, False))
        for d, negative in decisions:
            key = (d["media_asset_id"], d["source_start_seconds"], d["source_end_seconds"])
            for other in [k for k in latest if _same_material(k, key)]:
                del latest[other]
            latest[key] = negative
    rejected = [k for k, is_rejected in latest.items() if is_rejected]
    if not rejected:
        return 0
    count = 0
    for c in ranked:
        key = (c.media_asset_id, c.source_start, c.source_end)
        hits = [(max(r[1], c.source_start), min(r[2], c.source_end))
                for r in rejected if _same_material(key, r)]
        if not hits:
            continue
        c.rejected_ranges = sorted(hits)
        if c.kind == "visual" and _longest_free(c, c.rejected_ranges) >= REJECT_KEEP_REMAINDER:
            c.explanation += "; avoids a window rejected in an earlier revision"
            continue
        c.score *= REJECTED_PENALTY
        c.explanation += "; rejected in an earlier revision"
        count += 1
    ranked.sort(key=lambda c: (-c.score, c.order_key))
    return count


def _longest_free(c: Candidate, ranges: list[tuple[float, float]]) -> float:
    """Longest stretch of the candidate outside the (sorted) rejected ranges."""
    best, cursor = 0.0, c.source_start
    for a, b in ranges:
        best = max(best, a - cursor)
        cursor = max(cursor, b)
    return max(best, c.source_end - cursor)


def _same_material(a: tuple[str, float, float], b: tuple[str, float, float]) -> bool:
    return a[0] == b[0] and min(a[2], b[2]) - max(a[1], b[1]) > 0.05


def _without_excluded_feedback(ws: Workspace, examples: list[EditExample],
                               project_ids: set[str]) -> list[EditExample]:
    """Drop feedback examples recorded on plans of the given projects."""
    event_ids = sorted({e.feedback_event_id for e in examples if e.feedback_event_id})
    if not project_ids or not event_ids:
        return examples
    events = ws.repo.list(FeedbackEvent, id=event_ids)
    plans = {p.id: p.project_id for p in ws.repo.list(
        EditPlan, id=sorted({e.edit_plan_id for e in events}))}
    excluded = {e.id for e in events if plans.get(e.edit_plan_id) in project_ids}
    return [e for e in examples if e.feedback_event_id not in excluded]


def pick_profile(ws: Workspace, project: Project) -> CreatorProfile | None:
    """Latest profile whose scope matches the project's tags, else an unscoped one."""
    names = sorted({p.name for p in ws.repo.list(CreatorProfile)
                    if not p.name.startswith(EVAL_PROFILE_PREFIX)})
    latest = [lp for n in names if (lp := latest_profile(ws, n)) is not None]
    tags = set(project.content_tags)
    scoped = [p for p in latest if p.scope_tags and tags & set(p.scope_tags)]
    if scoped:
        return max(scoped, key=lambda p: (len(tags & set(p.scope_tags)), p.updated_at))
    unscoped = [p for p in latest if not p.scope_tags]
    return max(unscoped, key=lambda p: p.updated_at) if unscoped else None


@dataclass
class PlanningContext:
    ws: Workspace
    request: PlanRequest
    project: Project
    profile: CreatorProfile | None
    stats: ProfileStatistics
    prefs: ExplicitPreferences
    adjustments: PreferenceAdjustments
    pool: CandidatePool
    ranked: list[Candidate]
    music: list[MusicTrack]
    examples: list[EditExample] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # Resolved values (set by ``build``)
    driver: EditDriver = EditDriver.VISUAL
    ordering: Ordering = Ordering.CHRONOLOGICAL
    target: float = 60.0
    tolerance: float = 1.0
    output: OutputSettings = field(default_factory=OutputSettings)
    captions: CaptionSettings = field(default_factory=CaptionSettings)
    shot_dist: Distribution = field(default_factory=lambda: defaults.DEFAULT_SHOT_DURATION[
        EditDriver.VISUAL])
    section_dists: dict[str, Distribution] = field(default_factory=dict)
    pacing: list[tuple[float, float]] = field(default_factory=list)  # (position mid, multiplier)
    overlay_dist: Distribution = field(default_factory=lambda: defaults.DEFAULT_OVERLAY_DURATION)
    overlays_per_minute: float = 0.0
    cover_jump_cuts: bool = defaults.DEFAULT_COVER_JUMP_CUTS
    transition_rates: dict[str, float] = field(default_factory=dict)
    transition_seconds: dict[str, float] = field(default_factory=dict)
    fade_in: bool = False
    fade_out: bool = False
    pad_pre: float = defaults.DEFAULT_SPEECH_PAD_PRE
    pad_post: float = defaults.DEFAULT_SPEECH_PAD_POST
    beats_per_shot: Distribution | None = None
    offset_prior: float | None = None
    min_shot: float = 0.5
    max_shot: float | None = None
    max_pause: float = DEFAULT_MAX_KEPT_PAUSE
    max_pause_source: str = "default"
    _timings: dict[str, SpeechTiming] = field(default_factory=dict, repr=False)
    _tightenings: dict[tuple[str, float, float], Tightening] = field(default_factory=dict,
                                                                     repr=False)

    # ------------------------------------------------------------------ build

    @classmethod
    def build(cls, ws: Workspace, request: PlanRequest) -> PlanningContext:
        project = ws.repo.get(Project, request.project_id)
        profile = None
        if request.profile_id:
            profile = ws.repo.get(CreatorProfile, request.profile_id)
        elif request.use_profile:
            profile = pick_profile(ws, project)
        use_stats = request.use_profile and profile is not None
        stats = profile.statistics if use_stats and profile else ProfileStatistics()
        prefs = profile.explicit_preferences if profile else ExplicitPreferences()
        adjustments = (profile.adjustments if profile and request.use_feedback and use_stats
                       else PreferenceAdjustments())
        pool = CandidatePool(ws, project, asset_ids=request.include_asset_ids or None,
                             exclude_asset_ids=request.exclude_asset_ids or None)
        examples = load_examples(ws, profile) if (profile and request.use_examples) else []
        excluded = set(request.feedback_exclude_project_ids)
        if not request.use_feedback:
            examples = [e for e in examples if e.provenance != Provenance.FEEDBACK]
        else:
            examples = _without_excluded_feedback(ws, examples, excluded)
        ranked = Ranker(ws, pool, examples=examples).rank(request.instructions)
        penalised = (penalise_rejected(ws, project, ranked)
                     if request.use_feedback and project.id not in excluded else 0)
        ctx = cls(ws=ws, request=request, project=project, profile=profile, stats=stats,
                  prefs=prefs, adjustments=adjustments, pool=pool, ranked=ranked, music=[],
                  examples=examples)
        if profile:
            ctx.notes.append(f"profile {profile.name} v{profile.version} ({profile.id})"
                             + ("" if use_stats else " — statistics disabled for this run"))
        else:
            ctx.notes.append("no creator profile: using labelled defaults")
        ctx.notes.append(f"{len(examples)} historical examples available for ranking")
        if penalised:
            ctx.notes.append(f"{penalised} candidate(s) scored x{REJECTED_PENALTY} because they "
                             "were rejected in an earlier revision of this project [feedback]")
        ctx._resolve_music()
        ctx._resolve_driver()
        ctx._resolve_ordering()
        ctx._resolve_output()
        ctx._resolve_target()
        ctx._resolve_pacing()
        ctx._resolve_structure()
        if not ranked:
            raise EditorError("no usable footage candidates: ingest footage and run "
                              "'ave analyze' (segments at minimum) first")
        return ctx

    def note(self, what: str, value: object, source: str) -> None:
        self.notes.append(f"{what}: {value} [{source}]")

    # ------------------------------------------------------------------ pieces

    def _resolve_music(self) -> None:
        if not self.request.use_music:
            if self.request.music_asset_ids:
                raise EditorError("music asset ids were given but music is turned off")
            self.notes.append("no music requested")
            return
        ids = list(self.request.music_asset_ids)
        assets = {a.id: a for a in self.ws.assets(self.project.id, usable_only=True)}
        if not ids:
            ids = [a.id for a in sorted(assets.values(), key=lambda a: a.filename.lower())
                   if a.role == MediaRole.MUSIC and a.has_audio]
            if ids:
                self.notes.append(f"using {len(ids)} music asset(s) found in the project")
        for asset_id in ids:
            asset = assets.get(asset_id) or self.ws.repo.find(MediaAsset, asset_id)
            if asset is None or not asset.usable or not asset.has_audio:
                raise EditorError(f"music asset {asset_id} is missing or has no audio")
            if asset.project_id != self.project.id:
                raise EditorError(f"music asset {asset_id} belongs to another project")
            features = next(iter(self.ws.repo.list(AudioFeatures, media_asset_id=asset.id)),
                            None)
            if features is None or not features.beat_times:
                self.warnings.append(f"{asset.filename}: no beat analysis; run 'ave analyze' "
                                     "to cut on the beat")
            self.music.append(MusicTrack(asset, features))

    def footage_speech_share(self) -> float | None:
        assets = list(self.pool.assets.values())
        transcribed = [a for a in assets if a.stage_complete("transcript")]
        if not transcribed:
            return None
        total = sum(a.duration_seconds or 0 for a in transcribed)
        speech = sum(c.duration for c in self.pool.candidates
                     if c.kind == "speech" and self.pool.assets[c.media_asset_id] in transcribed)
        return speech / total if total else None

    def _resolve_driver(self) -> None:
        share = self.footage_speech_share()
        has_music = bool(self.music)
        if self.request.driver:
            self.driver = self.request.driver
            self.note("edit driver", self.driver.value, "request")
        elif self.prefs.driver:
            self.driver = self.prefs.driver
            self.note("edit driver", self.driver.value, "explicit preference")
        elif self.stats.inferred_driver:
            driver = self.stats.inferred_driver
            no_speech = share is not None and share < 0.05
            if driver in (EditDriver.SPEECH, EditDriver.MIXED) and no_speech:
                self.warnings.append("profile edits are speech-driven but this footage has almost "
                                     "no transcribed speech; cutting to picture instead")
                driver = EditDriver.MUSIC if has_music else EditDriver.VISUAL
            elif driver == EditDriver.MUSIC and not has_music:
                self.warnings.append("profile edits are cut to music but no music asset was "
                                     "given (--music); cutting to picture pacing instead")
                driver = EditDriver.VISUAL
            self.driver = driver
            self.note("edit driver", driver.value,
                      f"profile: {self.stats.driver_evidence or 'inferred'}")
        else:
            if share is not None and share >= 0.35:
                self.driver = EditDriver.MIXED if has_music else EditDriver.SPEECH
            elif has_music:
                self.driver = EditDriver.MUSIC
            else:
                self.driver = EditDriver.VISUAL
            share_txt = "unknown" if share is None else f"{share:.0%}"
            self.note("edit driver", self.driver.value,
                      f"footage: speech share {share_txt}, music {'yes' if has_music else 'no'}")
        if self.driver in (EditDriver.SPEECH, EditDriver.MIXED) and not any(
                c.kind == "speech" for c in self.ranked):
            self.warnings.append("speech-driven edit requested but no transcribed speech units "
                                 "exist; add transcripts or .srt sidecars")

    def _resolve_ordering(self) -> None:
        if self.request.ordering:
            self.ordering, src = self.request.ordering, "request"
        elif self.request.script_path:
            self.ordering, src = Ordering.SCRIPT, "script provided"
        elif self.prefs.ordering:
            self.ordering, src = self.prefs.ordering, "explicit preference"
        elif self.stats.inferred_ordering:
            self.ordering = self.stats.inferred_ordering
            src = f"profile: {self.stats.ordering_evidence}"
        else:
            self.ordering, src = Ordering.CHRONOLOGICAL, "default"
        if self.ordering == Ordering.SCRIPT and not self.request.script_path:
            raise EditorError("script ordering needs --script")
        self.note("ordering", self.ordering.value, src)

    def _resolve_output(self) -> None:
        r, p = self.request, self.prefs
        width, height = r.width or p.width, r.height or p.height
        aspect = r.aspect_ratio or p.aspect_ratio
        assets = list(self.pool.assets.values())
        if width and height:
            src = "request" if r.width else "explicit preference"
        elif aspect:
            value = parse_aspect(aspect)
            width, height = ((1920, _even(1920 / value)) if value >= 1
                             else (_even(1920 * value), 1920))
            src = f"aspect {aspect}"
        else:
            sizes = [a.display_size for a in assets if a.display_size]
            portrait = sum(1 for w, h in sizes if h > w) > len(sizes) / 2 if sizes else False
            width, height = (1080, 1920) if portrait else (1920, 1080)
            src = "footage orientation"
        rates = [round(a.fps, 3) for a in assets if a.fps]
        fps = r.fps or p.fps or (Counter(rates).most_common(1)[0][0] if rates else 30.0)
        fit = r.fit or p.fit or "crop"
        if fit not in ("crop", "pad"):
            raise EditorError("fit must be 'crop' or 'pad'")
        self.output = OutputSettings.model_validate({
            "width": _even(width), "height": _even(height), "fps": fps, "fit": fit,
            "loudness_target_lufs": p.loudness_target_lufs,
        })
        self.note("output", f"{self.output.width}x{self.output.height}@{fps:g} {fit}", src)
        captions = r.captions if r.captions is not None else bool(p.captions)
        burn = r.burn_in_captions if r.burn_in_captions is not None else bool(p.burn_in_captions)
        self.captions = CaptionSettings(enabled=captions, burn_in=captions and burn)

    def _resolve_target(self) -> None:
        r, p, s = self.request, self.prefs, self.stats
        if r.target_duration_seconds:
            self.target, src = r.target_duration_seconds, "request"
        elif p.target_duration_seconds:
            self.target, src = p.target_duration_seconds, "explicit preference"
        elif s.program_duration and s.program_duration.confidence != Confidence.NONE:
            self.target = s.program_duration.distribution.median
            src = f"profile median of {s.program_duration.distribution.n} edits"
        else:
            total = sum(c.duration for c in self.ranked if c.kind == "visual")
            speech = sum(c.duration for c in self.ranked if c.kind == "speech")
            if self.driver in (EditDriver.SPEECH, EditDriver.MIXED) and speech:
                self.target = max(10.0, 0.6 * speech)
            else:
                self.target = float(np.clip(0.3 * total, 10.0, 90.0))
            src = "default from available footage"
        self.target = round(self.target, 3)
        self.tolerance = r.duration_tolerance_seconds if r.duration_tolerance_seconds is not None \
            else max(0.5, 0.03 * self.target)
        self.note("target duration", f"{self.target:.1f}s ±{self.tolerance:.1f}s", src)

    def _scaled(self, dist: Distribution) -> Distribution:
        scale = self.adjustments.duration_scale
        return dist.scaled(scale.value) if scale is not None else dist

    def _resolve_pacing(self) -> None:
        s, p = self.stats, self.prefs
        if s.shot_duration and s.shot_duration.confidence != Confidence.NONE:
            self.shot_dist = self._scaled(s.shot_duration.distribution)
            src = (f"profile {s.shot_duration.provenance.value}, n={s.shot_duration.distribution.n}"
                   f", {s.shot_duration.confidence.value} confidence")
            for name, ds in s.shot_duration_by_section.items():
                if ds.distribution.n >= 3:
                    self.section_dists[name] = self._scaled(ds.distribution)
            bins = [b for b in s.pacing_curve if b.n >= 3]
            if len(bins) >= 3:
                overall = s.shot_duration.distribution.median or 1.0
                self.pacing = [((b.position_start + b.position_end) / 2,
                                b.median_shot_seconds / overall) for b in bins]
        else:
            self.shot_dist = defaults.DEFAULT_SHOT_DURATION[self.driver]
            src = "default"
        if self.adjustments.duration_scale:
            src += f", ×{self.adjustments.duration_scale.value:.2f} from corrections"
        self.note("shot length median", f"{self.shot_dist.median:.2f}s", src)
        self.min_shot = max(0.3, p.min_shot_seconds or min(0.5, self.shot_dist.min))
        self.max_shot = p.max_shot_seconds
        if s.beats_per_shot and s.beats_per_shot.distribution.n >= 3:
            self.beats_per_shot = s.beats_per_shot.distribution
            self.note("beats per shot", f"{self.beats_per_shot.median:.2f}", "profile")
        visual_examples = [e.in_offset_norm for e in self.examples
                           if e.in_offset_norm is not None and e.category != "speech"]
        if len(visual_examples) >= 5:
            self.offset_prior = float(np.clip(np.median(visual_examples), 0, 1))
            self.note("in-point within shots", f"{self.offset_prior:.2f}", "profile examples")

    def _resolve_structure(self) -> None:
        s = self.stats
        speechy = self.driver in (EditDriver.SPEECH, EditDriver.MIXED)
        has_broll = any(c.kind == "visual" for c in self.ranked)
        if s.overlay_duration and s.overlay_duration.distribution.n >= 3:
            self.overlay_dist = s.overlay_duration.distribution
        if speechy and has_broll:
            if s.overlays_per_minute is not None:
                self.overlays_per_minute = s.overlays_per_minute.value
                self.note("cutaways per minute", f"{self.overlays_per_minute:.1f}", "profile")
            else:
                self.overlays_per_minute = defaults.DEFAULT_OVERLAYS_PER_MINUTE
                self.note("cutaways per minute", self.overlays_per_minute, "default")
        if s.jump_cut_cover_rate is not None:
            self.cover_jump_cuts = s.jump_cut_cover_rate.value >= 0.5
            self.note("cover jump cuts", self.cover_jump_cuts, "profile")
        avoid = {t.lower() for t in self.prefs.avoid_transitions}
        for kind in ("crossfade", "dip_to_black"):
            rate = s.transition_rates[kind].value if kind in s.transition_rates else 0.0
            bias = self.adjustments.transition_bias.get(kind)
            if bias is not None:
                rate = float(np.clip(rate + bias.value, 0.0, 1.0))
            if kind in avoid:
                rate = 0.0
            if rate > 0:
                self.transition_rates[kind] = rate
                dur = s.transition_durations.get(kind)
                self.transition_seconds[kind] = dur.value if dur else \
                    defaults.DEFAULT_TRANSITION_SECONDS
                self.note(f"{kind} rate", f"{rate:.2f}", "profile")
        self.fade_in = bool(s.starts_with_fade_in and s.starts_with_fade_in.value >= 0.5)
        self.fade_out = bool(s.ends_with_fade_out and s.ends_with_fade_out.value >= 0.5)
        if s.speech_padding_pre and s.speech_padding_pre.distribution.n >= 3:
            self.pad_pre = float(np.clip(s.speech_padding_pre.distribution.median, -0.2, 1.5))
            self.note("lead-in before speech", f"{self.pad_pre:.2f}s", "profile")
        if s.speech_padding_post and s.speech_padding_post.distribution.n >= 3:
            self.pad_post = float(np.clip(s.speech_padding_post.distribution.median, -0.2, 2.0))
            self.note("tail after speech", f"{self.pad_post:.2f}s", "profile")
        self._resolve_max_pause()

    def _resolve_max_pause(self) -> None:
        s, lo, hi = self.stats, *MAX_KEPT_PAUSE_BOUNDS
        if self.prefs.max_pause_seconds:
            self.max_pause, self.max_pause_source = self.prefs.max_pause_seconds, \
                "explicit preference"
        elif s.max_kept_pause and s.max_kept_pause.confidence != Confidence.NONE:
            self.max_pause = float(np.clip(s.max_kept_pause.value, lo, hi))
            self.max_pause_source = "profile"
        else:
            self.max_pause, self.max_pause_source = DEFAULT_MAX_KEPT_PAUSE, "default"
        if self.driver in (EditDriver.SPEECH, EditDriver.MIXED) or \
                self.ordering == Ordering.SCRIPT:
            detail = self.max_pause_source
            if self.max_pause_source == "profile" and s.max_kept_pause:
                detail += f", n={s.max_kept_pause.n}, {s.max_kept_pause.confidence.value}"
            self.note("max kept pause", f"{self.max_pause:.2f}s", detail)

    # ------------------------------------------------------------------ helpers

    def shot_length(self, position: float, q: float) -> float:
        """Target shot length at normalized ``position`` for quantile ``q``."""
        section = "intro" if position < 0.1 else "outro" if position > 0.9 else "body"
        dist = self.section_dists.get(section, self.shot_dist)
        length = dist.quantile(q)
        if self.pacing and section == "body":
            xs, ys = zip(*self.pacing, strict=True)
            mid = float(np.interp(0.5, xs, ys))
            if mid > 0:
                length *= float(np.interp(position, xs, ys)) / mid
        if self.max_shot:
            length = min(length, self.max_shot)
        return max(self.min_shot, length)

    def speech_timing(self, asset_id: str) -> SpeechTiming:
        """Spoken spans of a footage asset (words, silence-trimmed or plain segments)."""
        if asset_id not in self._timings:
            audio = next(iter(self.ws.repo.list(AudioFeatures, media_asset_id=asset_id)), None)
            self._timings[asset_id] = speech_timing(self.pool.transcripts.get(asset_id), audio)
        return self._timings[asset_id]

    def tightening(self, asset_id: str, start: float, end: float) -> Tightening:
        """Pieces of the source range ``[start, end]`` left after cutting out pauses
        longer than ``max_pause``, keeping the creator's speech padding at each cut."""
        key = (asset_id, start, end)
        if key not in self._tightenings:
            self._tightenings[key] = tighten(
                self.speech_timing(asset_id), start, end, max_kept=self.max_pause,
                keep_pre=self.pad_pre, keep_post=self.pad_post, min_piece=self.min_shot,
                fps=self.output.fps)
        return self._tightenings[key]

    def speech_length(self, cand: Candidate, start: float | None = None,
                      end: float | None = None) -> float:
        """Length of a speech range once its long pauses are cut out (padding excluded).

        Tightening is measured on the range with the creator's full padding, as it is
        placed, so selection budgets match the clips the planner produces.
        """
        s = cand.source_start if start is None else start
        e = cand.source_end if end is None else end
        if cand.kind != "speech":
            return e - s
        cut = self.tightening(cand.media_asset_id, s - max(0.0, self.pad_pre),
                              e + max(0.0, self.pad_post))
        return e - s - sum(p.duration for p in cut.removed)

    def sentence_trim(self, cand: Candidate, max_length: float) -> tuple[float, float]:
        """Longest whole-sentence prefix whose tightened length fits ``max_length``."""
        return self.pool.sentence_trim(
            cand, max_length, length=lambda s, e: self.speech_length(cand, s, e))

    def beat_grid(self) -> list[float]:
        """Beat times on the program timeline (music bed starts at 0)."""
        beats: list[float] = []
        offset = 0.0
        for track in self.music:
            if track.features:
                beats += [offset + b for b in track.features.beat_times]
            offset += track.duration
        return beats

    def music_duration(self) -> float:
        return sum(t.duration for t in self.music)

    def script_lines(self) -> list[str]:
        if not self.request.script_path:
            return []
        path = Path(self.request.script_path)
        if not path.is_file():
            raise EditorError(f"script {path} not found")
        return parse_script(path.read_text(encoding="utf-8", errors="replace"))


def parse_script(text: str) -> list[str]:
    """Plain text or Fountain-like scripts: keep dialogue/narration lines.

    Scene headings (INT./EXT.), character cues (ALL CAPS lines), parentheticals and
    transitions (CUT TO:) are skipped; every other non-empty line is a line to match.
    """
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("(", "[[", "#", "=", "/*", "*/")):
            continue
        upper = line.upper()
        if upper.startswith(("INT.", "EXT.", "INT/EXT", "I/E")) or upper.endswith("TO:"):
            continue
        letters = [ch for ch in line if ch.isalpha()]
        if letters and line == upper and len(line) <= 40:
            continue  # character cue
        lines.append(line)
    return lines


def log_quantile_sequence(n: int, seed: int) -> list[float]:
    """Deterministic, well-spread quantiles in [0.15, 0.85] for shot-length variation."""
    rng = np.random.default_rng(seed)
    golden = (math.sqrt(5) - 1) / 2
    start = float(rng.uniform())
    return [0.15 + 0.7 * ((start + i * golden) % 1.0) for i in range(n)]
