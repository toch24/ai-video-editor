"""Build and version creator profiles from reference timelines."""

from __future__ import annotations

from ai_video_editor.domain.common import Provenance, new_id, utcnow
from ai_video_editor.domain.models import Project, ReferenceTimeline
from ai_video_editor.domain.profile import (
    CreatorProfile,
    ExplicitPreferences,
    PreferenceAdjustments,
)
from ai_video_editor.errors import NotFoundError
from ai_video_editor.style.examples import rebuild_examples
from ai_video_editor.style.statistics import compute_statistics, load_context, merge_statistics
from ai_video_editor.workspace import Workspace


def select_timelines(
    ws: Workspace,
    *,
    scope_tags: list[str] | None = None,
    timeline_ids: list[str] | None = None,
    exclude_timeline_ids: list[str] | None = None,
) -> list[ReferenceTimeline]:
    exclude = set(exclude_timeline_ids or [])
    if timeline_ids:
        timelines = [ws.repo.get(ReferenceTimeline, tid) for tid in timeline_ids]
    else:
        tags = {t.lower() for t in scope_tags or []}
        projects = {p.id: p for p in ws.repo.list(Project)}
        timelines = [
            t for t in ws.repo.list(ReferenceTimeline)
            if not tags or tags & set(projects[t.project_id].content_tags)
        ]
    return [t for t in timelines if t.id not in exclude]


def latest_profile(ws: Workspace, name: str) -> CreatorProfile | None:
    versions = ws.repo.list(CreatorProfile, name=name)
    return max(versions, key=lambda p: p.version) if versions else None


def resolve_profile(ws: Workspace, ref: str) -> CreatorProfile:
    found = ws.repo.find(CreatorProfile, ref)
    if found:
        return found
    latest = latest_profile(ws, ref)
    if latest is None:
        raise NotFoundError(f"profile '{ref}' not found")
    return latest


def build_profile(
    ws: Workspace,
    name: str,
    *,
    scope_tags: list[str] | None = None,
    timeline_ids: list[str] | None = None,
    exclude_timeline_ids: list[str] | None = None,
    explicit: ExplicitPreferences | None = None,
    persist: bool = True,
) -> CreatorProfile:
    """Compute a new profile version. Earlier versions are kept for comparison."""
    timelines = select_timelines(ws, scope_tags=scope_tags, timeline_ids=timeline_ids,
                                 exclude_timeline_ids=exclude_timeline_ids)
    ctxs = [load_context(ws, t) for t in timelines]
    timeline_ctxs = [c for c in ctxs if c.timeline.provenance == Provenance.TIMELINE]
    rendered_ctxs = [c for c in ctxs if c.timeline.provenance == Provenance.RENDERED_OUTPUT]
    stats = merge_statistics(
        compute_statistics(timeline_ctxs, Provenance.TIMELINE),
        compute_statistics(rendered_ctxs, Provenance.RENDERED_OUTPUT),
    )

    warnings: list[str] = []
    if not ctxs:
        warnings.append("no reference timelines in scope; planning will use labelled defaults")
    elif not timeline_ctxs:
        warnings.append(
            "built from rendered videos only: shot timing is observed, but clip selection, "
            "transitions and overlays cannot be learned without an editor timeline"
        )
    elif len(timeline_ctxs) < 3:
        warnings.append(
            f"only {len(timeline_ctxs)} reference timeline(s): values are tentative and "
            "confidence is capped at low"
        )
    total = sum(len(c.decisions) for c in timeline_ctxs)
    mapped = sum(1 for c in timeline_ctxs for d in c.decisions if c.mapped(d) is not None)
    if total and mapped / total < 0.7:
        warnings.append(
            f"{total - mapped} of {total} reference clips are not mapped to catalogued footage; "
            "selection examples and speech/beat statistics cover only the mapped clips"
        )
    if timeline_ctxs and stats.speech_coverage is None:
        warnings.append("speech coverage unknown: transcribe the reference footage to measure it")

    previous = latest_profile(ws, name)
    profile = CreatorProfile(
        id=new_id("prof"),
        name=name,
        version=(previous.version + 1) if previous else 1,
        parent_profile_id=previous.id if previous else None,
        scope_tags=sorted({t.lower() for t in scope_tags or []}),
        source_timeline_ids=[t.id for t in timelines],
        explicit_preferences=explicit or (
            previous.explicit_preferences if previous else ExplicitPreferences()),
        statistics=stats,
        adjustments=previous.adjustments if previous else PreferenceAdjustments(),
        warnings=warnings,
        created_at=utcnow(),
        updated_at=utcnow(),
    )
    if persist:
        rebuild_examples(ws, timeline_ctxs)
        ws.repo.save(profile)
    return profile
