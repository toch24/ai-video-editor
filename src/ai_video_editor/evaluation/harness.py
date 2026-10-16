"""Leave-one-out evaluation of the planner against the creator's own edits.

For each held-out reference timeline T, a profile is built from every *other* timeline in
scope (other edits of T's project are held out with it), the footage of T's project is
planned again under each ablation condition with T's program duration and music, and
the plan is compared with T (``evaluation.metrics``).

The numbers say how close a plan came to what the creator actually did with the same
footage. They are a proxy for style fidelity, not proof of quality, and with few held-out
edits they are noisy: the summary reports sample sizes and bootstrap intervals and says
"insufficient data" instead of guessing.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from ai_video_editor.domain.common import Provenance, new_id, utcnow
from ai_video_editor.domain.models import (
    AudioFeatures,
    FeedbackEvent,
    MediaRole,
    ReferenceTimeline,
)
from ai_video_editor.domain.plan import EditPlan
from ai_video_editor.domain.profile import EVAL_PROFILE_PREFIX, CreatorProfile
from ai_video_editor.errors import EditorError, NotFoundError
from ai_video_editor.evaluation.metrics import (
    METRICS,
    Direction,
    ReferenceView,
    comparable_value,
    comparison_direction,
    compute_metrics,
)
from ai_video_editor.planning.providers import LLMProvider
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import PlannerChoice, make_plan
from ai_video_editor.storage.records import EvaluationRecord
from ai_video_editor.style.profile_builder import build_profile, latest_profile
from ai_video_editor.style.statistics import TimelineContext, load_context
from ai_video_editor.workspace import Workspace

BASELINE = "baseline"
CI_LEVEL = 0.90
MIN_N_FOR_CI = 3
BOOTSTRAP_SAMPLES = 2000


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    use_profile: bool
    use_examples: bool
    use_feedback: bool


# Plan.md section 14, in order. The switches are the PlanRequest ablation flags.
CONDITIONS: dict[str, Condition] = {
    c.name: c for c in (
        Condition(BASELINE, "generic baseline (no profile)", False, False, False),
        Condition("statistics", "statistics-only profile", True, False, False),
        Condition("retrieval", "statistics + historical-example retrieval", True, True, False),
        Condition("corrections", "retrieval + corrections", True, True, True),
    )
}
ALL_CONDITIONS: tuple[str, ...] = tuple(CONDITIONS)


def condition_of(switches: dict[str, bool]) -> str:
    """Name the condition a plan was made under from ``PlannerInfo.conditions``."""
    for cond in CONDITIONS.values():
        if (switches.get("use_profile", True) == cond.use_profile
                and (not cond.use_profile
                     or (switches.get("use_examples", True) == cond.use_examples
                         and switches.get("use_feedback", True) == cond.use_feedback))):
            return cond.name
    return "custom"


USER_REVISION = "user_revision"
REVISION_PLANNERS = frozenset({"revision", "nle_reimport"})


def plan_condition(plan: EditPlan) -> str:
    """The condition a stored plan really represents, for labelling ratings.

    The switches alone are not enough: an everyday plan made without any profile has every
    switch on yet is the generic baseline, and a revision the user corrected by hand
    inherits its parent's switches but is the user's edit, not the planner's.
    """
    if plan.parent_plan_id or plan.planner.name in REVISION_PLANNERS:
        return USER_REVISION
    if plan.planner.profile_id is None:
        return BASELINE
    return condition_of(plan.planner.conditions)


# ------------------------------------------------------------------------- running


@dataclass
class EvaluationRun:
    run_id: str
    records: list[EvaluationRecord]
    profile_ids: dict[str, str] = field(default_factory=dict)  # holdout id -> eval profile
    notes: list[str] = field(default_factory=list)

    def summary(self) -> EvaluationSummary:
        return summarize(self.records)


def _lineage(ws: Workspace, profile: CreatorProfile) -> list[str]:
    out, current = [profile.id], profile.parent_profile_id
    while current and current not in out:
        out.append(current)
        parent = ws.repo.find(CreatorProfile, current)
        current = parent.parent_profile_id if parent else None
    return out


def _feedback_events(ws: Workspace, profile: CreatorProfile) -> list[FeedbackEvent]:
    return ws.repo.list(FeedbackEvent, profile_id=_lineage(ws, profile))


def default_corrections_source(ws: Workspace, scope_tags: list[str] | None = None
                               ) -> CreatorProfile | None:
    """The creator profile with the most recorded corrections (latest version per name).

    Profiles made by the harness are ignored. With scope tags, only profiles scoped to an
    overlapping tag (or unscoped) are considered.
    """
    tags = {t.lower() for t in scope_tags or []}
    best: tuple[int, str] | None = None
    chosen: CreatorProfile | None = None
    names = sorted({p.name for p in ws.repo.list(CreatorProfile)
                    if not p.name.startswith(EVAL_PROFILE_PREFIX)})
    for name in names:
        profile = latest_profile(ws, name)
        if profile is None or (tags and profile.scope_tags and not tags & set(
                profile.scope_tags)):
            continue
        n_events = len(_feedback_events(ws, profile))
        key = (n_events, profile.updated_at.isoformat())
        if n_events and (best is None or key > best):
            best, chosen = key, profile
    return chosen


def _corrections_profile(ws: Workspace, base: CreatorProfile, source: CreatorProfile | None,
                         holdout: ReferenceTimeline) -> tuple[CreatorProfile, list[str]]:
    """The leave-one-out profile plus the creator's correction history.

    Corrections are tied to a profile lineage (``load_examples``) and summarized in
    ``adjustments``, so the variant inherits both from ``source`` while keeping the
    leave-one-out statistics and timeline examples of ``base``.
    """
    if source is None:
        return base, ["no correction history found: this condition had the same inputs as "
                      "'retrieval'"]
    events = _feedback_events(ws, source)
    plan_ids = sorted({e.edit_plan_id for e in events})
    plans = ws.repo.list(EditPlan, id=plan_ids) if plan_ids else []
    leaked_plans = {p.id for p in plans if p.project_id == holdout.project_id}
    leaked = sum(1 for e in events if e.edit_plan_id in leaked_plans)
    variant = base.model_copy(deep=True, update={
        "id": new_id("prof"),
        "name": f"{base.name}:corrections",
        "version": 1,
        "parent_profile_id": source.id,
        "adjustments": source.adjustments.model_copy(deep=True),
        "created_at": utcnow(),
        "updated_at": utcnow(),
    })
    ws.repo.save(variant)
    notes = [f"corrections from profile {source.name} v{source.version} ({source.id}): "
             f"{len(events)} feedback event(s)"]
    if leaked:
        # Their examples and rejection penalties are excluded (feedback_exclude_project_ids)
        # but they are still part of the aggregate adjustments copied from ``source``.
        notes.append(f"NOT leave-one-out for corrections: {leaked} feedback event(s) come "
                     "from plans of the held-out project and shape the inherited "
                     "adjustments")
    return variant, notes


def _holdout_problem(ctx: TimelineContext, footage_ids: list[str]) -> str | None:
    if ctx.timeline.provenance != Provenance.TIMELINE:
        return "reference is not an editor timeline (rendered-only): no decisions to compare"
    ref = ReferenceView.from_context(ctx)
    if ref.program_duration <= 0 or not ref.v1:
        return "reference has no V1 program"
    if not ref.mapped_video:
        return "no reference clip is mapped to catalogued footage"
    if not footage_ids:
        return "the held-out project has no usable footage assets"
    return None


def _music_for(ws: Workspace, ctx: TimelineContext) -> tuple[list[str], list[str]]:
    """Music assets the creator used in the held-out edit, and notes about the choice."""
    notes: list[str] = []
    ids: list[str] = []
    for d in ctx.audio_decisions:
        asset = ctx.mapped(d)
        if asset is None or asset.role != MediaRole.MUSIC or asset.id in ids:
            continue
        if asset.project_id != ctx.project.id or not asset.usable or not asset.has_audio:
            notes.append(f"reference music {asset.filename} is not usable in this project")
            continue
        ids.append(asset.id)
    if not ids and any(a.role == MediaRole.MUSIC for a in ws.assets(ctx.project.id)):
        notes.append("the reference uses no project music, so the plan is made without music")
    return ids, notes


def run_evaluation(
    ws: Workspace,
    *,
    holdout_timeline_ids: list[str],
    run_id: str | None = None,
    scope_tags: list[str] | None = None,
    conditions: tuple[str, ...] | list[str] = ALL_CONDITIONS,
    planner: PlannerChoice = "baseline",
    provider: LLMProvider | None = None,
    corrections_profile: CreatorProfile | None = None,
    seed: int = 0,
) -> EvaluationRun:
    """Plan each held-out project under each condition and store one record per pair.

    ``scope_tags=None`` scopes each leave-one-out profile to the held-out project's own
    content tags, mirroring how everyday planning picks a profile; ``[]`` uses every other
    timeline. A failure of one holdout or condition is recorded in that record's notes and
    the run continues. Plans are persisted so they can be rated with the rubric afterwards.
    """
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise EditorError(f"unknown condition(s): {', '.join(unknown)} "
                          f"(choose from {', '.join(CONDITIONS)})")
    if not holdout_timeline_ids:
        raise EditorError("at least one held-out timeline is required")
    run_id = run_id or new_id("evalrun")
    if ws.repo.list(EvaluationRecord, run_id=run_id):
        # Re-using a run id would grow a lineage on its eval profiles, letting feedback on
        # earlier eval plans of the held-out project leak into the next run.
        raise EditorError(f"evaluation run '{run_id}' already exists; choose a new run id")
    source = corrections_profile
    if source is None and "corrections" in conditions:
        source = default_corrections_source(ws, scope_tags or None)

    run = EvaluationRun(run_id=run_id, records=[])
    for tid in dict.fromkeys(holdout_timeline_ids):
        run.records += _evaluate_holdout(ws, run, tid, scope_tags=scope_tags,
                                         conditions=list(conditions), planner=planner,
                                         provider=provider, source=source, seed=seed)
    return run


def _evaluate_holdout(
    ws: Workspace, run: EvaluationRun, timeline_id: str, *, scope_tags: list[str] | None,
    conditions: list[str], planner: PlannerChoice, provider: LLMProvider | None,
    source: CreatorProfile | None, seed: int,
) -> list[EvaluationRecord]:
    records = [EvaluationRecord(id=new_id("evr"), run_id=run.run_id, condition=c,
                                holdout_timeline_id=timeline_id) for c in conditions]

    def fail_all(reason: str) -> list[EvaluationRecord]:
        for r in records:
            r.notes.append(reason)
        ws.repo.save_many(records)
        return records

    timeline = ws.repo.find(ReferenceTimeline, timeline_id)
    if timeline is None:
        return fail_all(f"skipped: reference timeline {timeline_id} not found")
    ctx = load_context(ws, timeline)
    footage = sorted(a.id for a in ws.assets(timeline.project_id, usable_only=True)
                     if a.role == MediaRole.FOOTAGE)
    problem = _holdout_problem(ctx, footage)
    if problem:
        return fail_all(f"skipped: {problem}")
    tags = list(ctx.project.content_tags) if scope_tags is None else scope_tags
    # Other edits of the same footage (a short cut of the same trip, say) would point
    # retrieval at the very shots the held-out edit used, so they are held out too.
    same_project = sorted({timeline.id, *(t.id for t in ws.repo.list(
        ReferenceTimeline, project_id=timeline.project_id))})
    try:
        profile = build_profile(ws, f"{EVAL_PROFILE_PREFIX}{run.run_id}:{timeline.id}",
                                scope_tags=tags, exclude_timeline_ids=same_project,
                                persist=True)
    except Exception as exc:  # recorded per holdout so one bad timeline does not stop a run
        return fail_all(f"failed: building the leave-one-out profile: "
                        f"{type(exc).__name__}: {exc}")
    if set(same_project) & set(profile.source_timeline_ids):  # never score on training data
        raise EditorError(f"leave-one-out violated for {timeline.id}")
    run.profile_ids[timeline.id] = profile.id
    scope = f"tags {', '.join(profile.scope_tags)}" if profile.scope_tags else "unscoped"
    shared = [f"leave-one-out profile {profile.id} ({scope}) from "
              f"{len(profile.source_timeline_ids)} timeline(s) of other projects"]
    if len(same_project) > 1:
        shared.append(f"{len(same_project) - 1} other timeline(s) of the held-out project "
                      "also excluded from the profile")
    if not profile.source_timeline_ids:
        shared.append("no other reference timelines in scope: profile conditions use "
                      "labelled defaults")
    music, music_notes = _music_for(ws, ctx)
    shared += music_notes
    features = {f.media_asset_id: f for f in ws.repo.list(AudioFeatures, media_asset_id=music)}

    for record in records:
        cond = CONDITIONS[record.condition]
        record.notes += shared
        try:
            plan_profile = None
            if cond.use_profile:
                plan_profile = profile
                if cond.use_feedback:
                    plan_profile, extra = _corrections_profile(ws, profile, source, timeline)
                    record.notes += extra
            request = PlanRequest(
                project_id=timeline.project_id,
                profile_id=plan_profile.id if plan_profile else None,
                target_duration_seconds=ctx.program_duration,
                music_asset_ids=music,
                use_music=bool(music),
                include_asset_ids=footage,
                seed=seed,
                use_profile=cond.use_profile,
                use_examples=cond.use_examples,
                use_feedback=cond.use_feedback,
                # Rejections and feedback examples recorded on plans of the held-out
                # footage would tell the planner the answer, whatever profile they used.
                feedback_exclude_project_ids=[timeline.project_id],
            )
            result = make_plan(ws, request, planner=planner, provider=provider, persist=True)
            plan = result.plan
            record.edit_plan_id = plan.id
            record.notes.append(f"planner {plan.planner.name} {plan.planner.version}")
            record.notes += [f"plan warning: {w}" for w in plan.warnings[:5]]
            record.metrics = compute_metrics(plan, ctx, music_features=features)
        except Exception as exc:  # recorded per condition; the run continues
            record.notes.append(f"failed: {type(exc).__name__}: {exc}")
        ws.repo.save(record)
    return records


def load_run(ws: Workspace, run_id: str) -> list[EvaluationRecord]:
    records = ws.repo.list(EvaluationRecord, run_id=run_id)
    if not records:
        raise NotFoundError(f"evaluation run '{run_id}' not found")
    return records


def failed(record: EvaluationRecord) -> bool:
    return record.edit_plan_id is None


# ------------------------------------------------------------------------- summary


class MetricSummary(BaseModel):
    n: int
    mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    note: str | None = None


class PairedComparison(BaseModel):
    """Condition minus baseline on the same held-out edits (see ``comparable_value``)."""

    n: int
    direction: Direction
    mean_diff: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    verdict: str


class ConditionSummary(BaseModel):
    condition: str
    label: str
    attempted: int
    succeeded: int
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    vs_baseline: dict[str, PairedComparison] = Field(default_factory=dict)


class EvaluationSummary(BaseModel):
    run_ids: list[str]
    holdout_timeline_ids: list[str]
    conditions: dict[str, ConditionSummary] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def insufficient(n: int) -> str:
    return f"insufficient data (n={n})"


def bootstrap_ci(values: list[float], *, level: float = CI_LEVEL,
                 samples: int = BOOTSTRAP_SAMPLES, seed: int = 0
                 ) -> tuple[float, float] | None:
    """Percentile bootstrap interval of the mean; None below ``MIN_N_FOR_CI`` values."""
    if len(values) < MIN_N_FOR_CI:
        return None
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(samples, arr.size), replace=True).mean(axis=1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return float(lo), float(hi)


def _summarize_values(values: list[float]) -> MetricSummary:
    if not values:
        return MetricSummary(n=0, note="undefined for every held-out edit")
    ci = bootstrap_ci(values)
    return MetricSummary(n=len(values), mean=float(np.mean(values)),
                         ci_low=ci[0] if ci else None, ci_high=ci[1] if ci else None,
                         note=None if ci else insufficient(len(values)))


def _paired(name: str, diffs: list[float]) -> PairedComparison:
    direction = comparison_direction(name)
    if len(diffs) < MIN_N_FOR_CI:
        return PairedComparison(n=len(diffs), direction=direction,
                                mean_diff=float(np.mean(diffs)) if diffs else None,
                                verdict=insufficient(len(diffs)))
    ci = bootstrap_ci(diffs)
    assert ci is not None
    lo, hi = ci
    better_if_negative = direction == "lower"
    if hi < 0:
        verdict = "closer to the creator's edit" if better_if_negative else \
            "further from the creator's edit"
    elif lo > 0:
        verdict = "further from the creator's edit" if better_if_negative else \
            "closer to the creator's edit"
    else:
        verdict = f"no clear difference ({int(CI_LEVEL * 100)}% CI includes 0)"
    return PairedComparison(n=len(diffs), direction=direction, mean_diff=float(np.mean(diffs)),
                            ci_low=lo, ci_high=hi, verdict=verdict)


def summarize(records: list[EvaluationRecord]) -> EvaluationSummary:
    """Per-condition means with bootstrap CIs, and paired differences vs the baseline."""
    run_ids = sorted({r.run_id for r in records})
    holdouts = sorted({r.holdout_timeline_id for r in records})
    summary = EvaluationSummary(run_ids=run_ids, holdout_timeline_ids=holdouts)
    by_cond: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        by_cond[r.condition].append(r)
    order = [c for c in CONDITIONS if c in by_cond] + sorted(set(by_cond) - set(CONDITIONS))

    # Pair on (run, holdout) so records from several runs can be pooled.
    def keyed(cond: str, metric: str) -> dict[tuple[str, str], float]:
        out = {}
        for r in by_cond.get(cond, []):
            v = comparable_value(metric, r.metrics.get(metric))
            if not failed(r) and v is not None:
                out[(r.run_id, r.holdout_timeline_id)] = v
        return out

    for cond in order:
        recs = by_cond[cond]
        ok = [r for r in recs if not failed(r)]
        cs = ConditionSummary(
            condition=cond,
            label=CONDITIONS[cond].label if cond in CONDITIONS else cond,
            attempted=len(recs), succeeded=len(ok))
        for metric in METRICS:
            values = [v for r in ok if (v := r.metrics.get(metric)) is not None]
            cs.metrics[metric] = _summarize_values(values)
            if cond == BASELINE or BASELINE not in by_cond or METRICS[metric].direction == "info":
                continue
            base, mine = keyed(BASELINE, metric), keyed(cond, metric)
            diffs = [mine[k] - base[k] for k in sorted(mine.keys() & base.keys())]
            cs.vs_baseline[metric] = _paired(metric, diffs)
        summary.conditions[cond] = cs

    n = len(holdouts)
    if n < MIN_N_FOR_CI:
        summary.notes.append(f"{insufficient(n)}: {n} held-out edit(s); at least "
                             f"{MIN_N_FOR_CI} are needed for intervals and comparisons")
    if BASELINE not in by_cond:
        summary.notes.append("no baseline condition in these records: no paired comparison")
    n_failed = sum(1 for r in records if failed(r))
    if n_failed:
        summary.notes.append(f"{n_failed} of {len(records)} plan(s) failed or were skipped; "
                             "see per-holdout notes")
    return summary


# ------------------------------------------------------------------------- report


def _fmt(v: float | None, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _cell(m: MetricSummary) -> str:
    if m.n == 0:
        return "n/a (n=0)"
    ci = f" [{_fmt(m.ci_low)}, {_fmt(m.ci_high)}]" if m.ci_low is not None else ""
    return f"{_fmt(m.mean)}{ci} (n={m.n})"


def _paired_cell(p: PairedComparison) -> str:
    if p.ci_low is None:
        return f"{_fmt(p.mean_diff, 3)} — {p.verdict}"
    return f"{p.mean_diff:+.3f} [{p.ci_low:+.3f}, {p.ci_high:+.3f}] (n={p.n}) — {p.verdict}"


def render_report(records: list[EvaluationRecord], summary: EvaluationSummary | None = None
                  ) -> str:
    summary = summary or summarize(records)
    n = len(summary.holdout_timeline_ids)
    conds = list(summary.conditions)
    lines = [
        f"# Evaluation {', '.join(summary.run_ids)}",
        "",
        f"**What this measures.** Similarity of generated plans to the creator's own edit of "
        f"the same footage, on {n} held-out edit(s). Each held-out edit was excluded from the "
        "profile used to plan it (leave-one-out). These are similarity-to-the-creator's-own-"
        "edit measures: they do not prove that a plan is good, or better than another, and "
        "they say nothing about how it looks or feels. Use `ave eval rubric` / `ave eval "
        "rate` for the creator's subjective ratings.",
        "",
        f"Intervals are {int(CI_LEVEL * 100)}% percentile-bootstrap intervals of the mean "
        f"over held-out edits, shown only when n >= {MIN_N_FOR_CI}.",
        "",
    ]
    for note in summary.notes:
        lines.append(f"> {note}")
    if summary.notes:
        lines.append("")

    lines += ["## Conditions", "", "| condition | description | plans | failed/skipped |",
              "| --- | --- | --- | --- |"]
    for c in summary.conditions.values():
        lines.append(f"| {c.condition} | {c.label} | {c.succeeded} | "
                     f"{c.attempted - c.succeeded} |")

    lines += ["", "## Objective metrics (mean [CI] (n))", "",
              "| metric | better | " + " | ".join(conds) + " |",
              "| --- | --- | " + " | ".join("---" for _ in conds) + " |"]
    for name, info in METRICS.items():
        cells = [_cell(summary.conditions[c].metrics[name]) for c in conds]
        better = {"closer_to_1": "≈1"}.get(info.direction, info.direction)
        lines.append(f"| {name} | {better} | " + " | ".join(cells) + " |")

    compared = [c for c in conds if summary.conditions[c].vs_baseline]
    if compared:
        lines += ["", "## Paired difference vs generic baseline (condition − baseline)", "",
                  "Computed on the same held-out edits. `median_shot_ratio` is compared as "
                  "|ln ratio| (lower is better).", "",
                  "| metric | " + " | ".join(compared) + " |",
                  "| --- | " + " | ".join("---" for _ in compared) + " |"]
        for name in METRICS:
            if METRICS[name].direction == "info":
                continue
            cells = [_paired_cell(summary.conditions[c].vs_baseline[name]) for c in compared]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "## Held-out edits", ""]
    by_holdout: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        by_holdout[r.holdout_timeline_id].append(r)
    for tid in sorted(by_holdout):
        lines.append(f"### {tid}")
        for r in sorted(by_holdout[tid], key=lambda r: (r.run_id, conds.index(r.condition)
                                                         if r.condition in conds else 99)):
            status = f"plan {r.edit_plan_id}" if r.edit_plan_id else "no plan"
            lines.append(f"- **{r.condition}** ({r.run_id}): {status}")
            lines += [f"  - {note}" for note in r.notes]
        lines.append("")

    lines += ["## Metric definitions", ""]
    for name, info in METRICS.items():
        lines.append(f"- `{name}` ({info.unit}; better: {info.direction}): {info.description}")
    return "\n".join(lines) + "\n"


def write_report(ws: Workspace, run_id: str, text: str) -> Path:
    path = ws.output_path("eval", f"{run_id}.md")
    path.write_text(text, encoding="utf-8")
    return path
