"""Transparent preference updates learned from corrections.

Adjustments are recomputed from *all* feedback events of a profile's lineage every time,
never accumulated incrementally, so replaying the same history always gives the same
profile, and every value can be traced to its events. Each estimate is shrunk towards
"no change" by ``n / (n + PRIOR_EVENTS)``: one correction nudges the planner a little and
never becomes a universal rule (plan.md section 13). A new profile version is written;
earlier versions, statistics and explicit preferences are left untouched.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from ai_video_editor.domain.common import Provenance, new_id, utcnow
from ai_video_editor.domain.models import FeedbackEvent, FeedbackType
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.domain.profile import (
    CreatorProfile,
    PreferenceAdjustments,
    Stat,
    confidence_for,
)
from ai_video_editor.errors import NotFoundError
from ai_video_editor.style.profile_builder import latest_profile
from ai_video_editor.workspace import Workspace

PRIOR_EVENTS = 5  # pseudo-observations of "no change" behind every adjustment
MAX_TRIM_RATIO = 3.0  # one trim counts at most as a 3x lengthening/shortening
TRANSITION_TYPES = ("crossfade", "dip_to_black")


def shrink(n: int) -> float:
    return n / (n + PRIOR_EVENTS) if n > 0 else 0.0


def profile_lineage(ws: Workspace, profile: CreatorProfile) -> list[str]:
    """This profile and all its ancestors, newest first."""
    out, seen = [profile.id], {profile.id}
    current = profile.parent_profile_id
    while current and current not in seen:
        out.append(current)
        seen.add(current)
        parent = ws.repo.find(CreatorProfile, current)
        current = parent.parent_profile_id if parent else None
    return out


def lineage_events(ws: Workspace, profile: CreatorProfile) -> list[FeedbackEvent]:
    events = ws.repo.list(FeedbackEvent, profile_id=profile_lineage(ws, profile))
    return sorted(events, key=lambda e: (e.created_at, e.id))


def _v1(decision: dict[str, Any] | None) -> bool:
    return bool(decision) and (decision or {}).get("track", Track.V1.value) == Track.V1.value


def _timeline_duration(decision: dict[str, Any]) -> float:
    return (decision["source_end_seconds"] - decision["source_start_seconds"]) / float(
        decision.get("speed") or 1.0)


def _transition_type(decision: dict[str, Any] | None) -> str:
    return str(((decision or {}).get("transition_in") or {}).get("type") or "cut")


def compute_adjustments(ws: Workspace, events: list[FeedbackEvent]) -> PreferenceAdjustments:
    """Shrunk, explainable adjustments from feedback events (see the module docstring)."""
    adj = PreferenceAdjustments(events_used=len(events))
    if not events:
        adj.notes.append("no feedback events for this profile yet")
        return adj

    # Shot-length scale from V1 trims: ratio of revised to original timeline duration.
    logs: list[float] = []
    trim_plans: set[str] = set()
    for e in events:
        if e.event_type != FeedbackType.TRIM:
            continue
        before, after = e.original_decision, e.revised_decision
        if not (_v1(before) and _v1(after)) or before is None or after is None:
            continue
        a, b = _timeline_duration(before), _timeline_duration(after)
        if a <= 0 or b <= 0:
            continue
        logs.append(float(np.clip(math.log(b / a), -math.log(MAX_TRIM_RATIO),
                                  math.log(MAX_TRIM_RATIO))))
        trim_plans.add(e.edit_plan_id)
    if logs:
        n = len(logs)
        k = shrink(n)
        median = float(np.median(logs))
        adj.duration_scale = Stat(
            value=round(math.exp(k * median), 4), n=n, sources=len(trim_plans),
            provenance=Provenance.FEEDBACK, confidence=confidence_for(n, len(trim_plans)),
            note=f"median trim ratio {math.exp(median):.2f} over {n} V1 trim(s), shrunk by "
                 f"{k:.2f} = n/(n+{PRIOR_EVENTS})")

    # Transition bias: net additions per V1 cut in the plans that were reviewed.
    plan_ids = sorted({e.edit_plan_id for e in events})
    cuts = 0
    for plan in ws.repo.list(EditPlan, id=plan_ids):
        cuts += max(0, len(plan.track_clips(Track.V1)) - 1)
    added: Counter[str] = Counter()
    removed: Counter[str] = Counter()
    trans_plans: dict[str, set[str]] = {}
    for e in events:
        if e.event_type != FeedbackType.TRANSITION or not _v1(e.original_decision):
            continue
        old, new = _transition_type(e.original_decision), _transition_type(e.revised_decision)
        if old == new:
            continue  # only a duration change
        if new in TRANSITION_TYPES:
            added[new] += 1
            trans_plans.setdefault(new, set()).add(e.edit_plan_id)
        if old in TRANSITION_TYPES:
            removed[old] += 1
            trans_plans.setdefault(old, set()).add(e.edit_plan_id)
    for kind in TRANSITION_TYPES:
        n = added[kind] + removed[kind]
        if n == 0 or cuts == 0:
            continue
        value = shrink(n) * (added[kind] - removed[kind]) / cuts
        sources = len(trans_plans.get(kind, set()))
        adj.transition_bias[kind] = Stat(
            value=round(value, 4), n=n, sources=sources, provenance=Provenance.FEEDBACK,
            confidence=confidence_for(n, sources),
            note=f"{added[kind]} added, {removed[kind]} removed over {cuts} V1 cut(s), "
                 f"shrunk by {shrink(n):.2f}")

    adj.order_changes = sum(1 for e in events if e.event_type == FeedbackType.REORDER)
    counts = Counter(e.event_type.value for e in events)
    adj.notes.append(f"{len(events)} feedback event(s) from {len(plan_ids)} plan(s): "
                     + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if adj.duration_scale is not None:
        adj.notes.append(f"shot lengths x{adj.duration_scale.value:.3f} "
                         f"({adj.duration_scale.note})")
    for kind, stat in sorted(adj.transition_bias.items()):
        adj.notes.append(f"{kind} rate {stat.value:+.3f} ({stat.note})")
    if adj.order_changes:
        adj.notes.append(f"{adj.order_changes} reorder(s) recorded; ordering strategy unchanged "
                         "(reported only)")
    return adj


def update_profile_from_feedback(ws: Workspace, profile_name: str, *,
                                 persist: bool = True) -> CreatorProfile:
    """New version of ``profile_name`` whose adjustments reflect all lineage feedback."""
    current = latest_profile(ws, profile_name)
    if current is None:
        raise NotFoundError(f"profile '{profile_name}' not found")
    events = lineage_events(ws, current)
    profile = current.model_copy(deep=True, update={
        "id": new_id("prof"), "version": current.version + 1,
        "parent_profile_id": current.id, "adjustments": compute_adjustments(ws, events),
        "created_at": utcnow(), "updated_at": utcnow(),
    })
    if persist:
        ws.repo.save(profile)
    return profile
