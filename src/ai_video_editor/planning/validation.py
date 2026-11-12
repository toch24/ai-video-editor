"""Deterministic plan validation. A plan must pass before it can be rendered.

Nothing in a plan is trusted: referenced assets, source ranges, timeline arithmetic,
operations and paths are all checked against the catalog and the project's roots.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from ai_video_editor.domain.models import AssetStatus, MediaAsset, Project
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.domain.profile import CreatorProfile
from ai_video_editor.errors import PathNotAllowedError
from ai_video_editor.workspace import Workspace, ensure_within

TIME_EPS = 2e-3
Report = Callable[[str], None]
SPEED_RANGE = (0.25, 4.0)
# Ranges FFmpeg (or a sane mix) accepts; checked before the first encode so a bad value
# cannot fail the render at the very last step.
MAX_DIMENSION = 8192
FPS_RANGE = (1.0, 240.0)
LOUDNESS_RANGE = (-70.0, -5.0)  # loudnorm's I
GAIN_RANGE = (-60.0, 24.0)
# Plan ids name output and cache files (renders/<id>_draft.mp4, exports/<id>.otio).
SAFE_PLAN_ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_plan(ws: Workspace, plan: EditPlan, *,
                  profile: CreatorProfile | None = None) -> ValidationReport:
    report = ValidationReport()
    err, warn = report.errors.append, report.warnings.append
    if not SAFE_PLAN_ID.fullmatch(plan.id):
        err(f"plan id '{plan.id}' may only contain letters, digits, '_' and '-'")
        return report  # nothing may be written under a path-like id
    project = ws.repo.find(Project, plan.project_id)
    if project is None:
        err(f"project {plan.project_id} does not exist")
        return report
    if not _check_finite(plan, err):
        return report  # every later range check would silently pass on NaN
    ids = sorted({c.media_asset_id for c in plan.clips})
    assets = {a.id: a for a in ws.repo.list(MediaAsset, id=ids)}

    seen_ids: set[str] = set()
    for clip in plan.clips:
        label = f"clip {clip.id}"
        if clip.id in seen_ids:
            err(f"{label}: duplicate clip id")
        seen_ids.add(clip.id)
        asset = assets.get(clip.media_asset_id)
        if asset is None:
            err(f"{label}: asset {clip.media_asset_id} does not exist")
            continue
        _check_asset(asset, project, clip.track, label, err)
        if clip.source_start_seconds < -TIME_EPS:
            err(f"{label}: source start {clip.source_start_seconds:.3f}s is negative")
        if clip.source_end_seconds - clip.source_start_seconds <= TIME_EPS:
            err(f"{label}: empty or negative source range")
        duration = asset.duration_seconds or 0.0
        frame = 1.0 / (asset.fps or 25.0)
        if clip.source_end_seconds > duration + frame + TIME_EPS:
            err(f"{label}: source end {clip.source_end_seconds:.3f}s exceeds "
                f"{asset.filename} duration {duration:.3f}s")
        if not SPEED_RANGE[0] <= clip.speed <= SPEED_RANGE[1]:
            err(f"{label}: speed {clip.speed} outside supported {SPEED_RANGE}")
        if clip.timeline_start_seconds < -TIME_EPS:
            err(f"{label}: negative timeline start")

    _check_primary(plan, err)
    program = plan.program_duration
    _check_secondary(plan, program, err)

    if abs(program - plan.target_duration_seconds) > plan.duration_tolerance_seconds + TIME_EPS:
        err(f"program is {program:.2f}s but target is {plan.target_duration_seconds:.2f}s "
            f"±{plan.duration_tolerance_seconds:.2f}s")
    if profile is not None:
        avoid = {t.lower() for t in profile.explicit_preferences.avoid_transitions}
        for clip in plan.clips:
            if clip.transition_in.type in avoid:
                err(f"clip {clip.id}: transition '{clip.transition_in.type}' is in the creator's "
                    "avoid list")
    out = plan.output
    if out.width % 2 or out.height % 2:
        err("output width and height must be even")
    if out.fade_in_seconds + out.fade_out_seconds > program + TIME_EPS and program > 0:
        err("program fades are longer than the program")
    for message in render_limit_errors(plan):
        err(message)
    if plan.captions.enabled:
        speech_clips = [c for c in plan.track_clips(Track.V1) if c.use_source_audio]
        if not speech_clips:
            warn("captions requested but no V1 clip carries source audio")
    return report


def render_limit_errors(plan: EditPlan) -> list[str]:
    """Plan values FFmpeg would reject (or that make no sense to mix) at render time."""
    errors: list[str] = []

    def check(label: str, value: float, lo: float, hi: float) -> None:
        if not (math.isfinite(value) and lo <= value <= hi):
            errors.append(f"{label} is {value} (must be between {lo:g} and {hi:g})")

    out = plan.output
    check("output width", out.width, 16, MAX_DIMENSION)
    check("output height", out.height, 16, MAX_DIMENSION)
    check("output fps", out.fps, *FPS_RANGE)
    if out.loudness_target_lufs is not None:
        check("loudness target (LUFS)", out.loudness_target_lufs, *LOUDNESS_RANGE)
    check("output fade in", out.fade_in_seconds, 0.0, math.inf)
    check("output fade out", out.fade_out_seconds, 0.0, math.inf)
    check("music duck (dB)", plan.music_duck_db, GAIN_RANGE[0], 0.0)
    for clip in plan.clips:
        check(f"clip {clip.id}: gain (dB)", clip.gain_db, *GAIN_RANGE)
        check(f"clip {clip.id}: fade in", clip.fade_in_seconds, 0.0, math.inf)
        check(f"clip {clip.id}: fade out", clip.fade_out_seconds, 0.0, math.inf)
    return errors


_CLIP_NUMBERS = ("source_start_seconds", "source_end_seconds", "timeline_start_seconds",
                 "speed", "gain_db", "fade_in_seconds", "fade_out_seconds")


def _check_finite(plan: EditPlan, err: Report) -> bool:
    """Plans built with model_copy/model_construct bypass the schema's NaN/inf guard."""
    ok = True

    def check(label: str, value: float | None) -> None:
        nonlocal ok
        if value is not None and not math.isfinite(value):
            err(f"{label} must be a finite number (got {value})")
            ok = False

    check("target duration", plan.target_duration_seconds)
    check("duration tolerance", plan.duration_tolerance_seconds)
    check("music duck", plan.music_duck_db)
    for name in ("fps", "loudness_target_lufs", "fade_in_seconds", "fade_out_seconds"):
        check(f"output {name}", getattr(plan.output, name))
    for clip in plan.clips:
        for name in _CLIP_NUMBERS:
            check(f"clip {clip.id}: {name}", getattr(clip, name))
        check(f"clip {clip.id}: transition duration", clip.transition_in.duration_seconds)
    return ok


def _check_asset(asset: MediaAsset, project: Project, track: Track, label: str,
                 err: Report) -> None:
    if asset.project_id != project.id:
        err(f"{label}: asset {asset.id} belongs to another project")
    if asset.status in (AssetStatus.MISSING, AssetStatus.UNREADABLE):
        err(f"{label}: {asset.filename} is {asset.status.value}")
    try:
        ensure_within(asset.path, project.media_roots, what="media path")
    except PathNotAllowedError as exc:
        err(f"{label}: {exc}")
    if track in (Track.V1, Track.V2) and not asset.has_video:
        err(f"{label}: {asset.filename} has no video stream for track {track.value}")
    if track == Track.M1 and not asset.has_audio:
        err(f"{label}: {asset.filename} has no audio stream for the music track")


def _check_primary(plan: EditPlan, err: Report) -> None:
    v1 = plan.track_clips(Track.V1)
    if not v1:
        err("the plan has no primary (V1) clips")
        return
    if abs(v1[0].timeline_start_seconds) > TIME_EPS:
        err(f"V1 must start at 0 (starts at {v1[0].timeline_start_seconds:.3f}s)")
    if v1[0].transition_in.type != "cut":
        err("the first V1 clip cannot have an incoming transition; use output fades")
    for prev, clip in itertools.pairwise(v1):
        expected = prev.timeline_end_seconds
        trans = clip.transition_in
        if trans.type == "crossfade":
            if trans.duration_seconds <= 0:
                err(f"clip {clip.id}: crossfade needs a positive duration")
            if trans.duration_seconds >= min(prev.timeline_duration, clip.timeline_duration):
                err(f"clip {clip.id}: crossfade longer than an adjacent clip")
            expected -= trans.duration_seconds
        elif trans.type == "dip_to_black" and (
                trans.duration_seconds > min(prev.timeline_duration, clip.timeline_duration)):
            err(f"clip {clip.id}: dip to black longer than an adjacent clip")
        gap = clip.timeline_start_seconds - expected
        if gap > TIME_EPS:
            err(f"clip {clip.id}: {gap:.3f}s gap on V1 before it")
        elif gap < -TIME_EPS:
            err(f"clip {clip.id}: overlaps the previous V1 clip by {-gap:.3f}s "
                "without a matching crossfade")


def _check_secondary(plan: EditPlan, program: float, err: Report) -> None:
    for track in (Track.V2, Track.M1):
        clips = plan.track_clips(track)
        for clip in clips:
            if clip.transition_in.type != "cut":
                err(f"clip {clip.id}: transitions are only supported on V1")
            if clip.timeline_end_seconds > program + TIME_EPS:
                err(f"clip {clip.id}: {track.value} clip extends past the program end")
        for prev, clip in itertools.pairwise(clips):
            if clip.timeline_start_seconds < prev.timeline_end_seconds - TIME_EPS:
                err(f"clip {clip.id}: overlaps clip {prev.id} on {track.value}")
