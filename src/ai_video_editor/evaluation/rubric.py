"""Creator rating rubric for draft edits (plan.md section 14, editorial evaluation).

Objective similarity metrics cannot say whether an edit *feels* like the creator's work,
so the creator rates drafts on a fixed 1-5 rubric and counts the corrections they would
still make. Ratings are stored per plan with the plan's ablation condition, which lets
subjective outcomes be compared across conditions separately from the objective ones.
The rubric sheet does not show the condition, so ratings can be collected blind.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.evaluation.harness import (
    CONDITIONS,
    MIN_N_FOR_CI,
    condition_of,
    insufficient,
)
from ai_video_editor.storage.records import RatingRecord
from ai_video_editor.workspace import Workspace

SCALE: dict[int, str] = {
    1: "not at all — I would redo this from scratch",
    2: "poor — mostly wrong, a few usable parts",
    3: "acceptable — recognisable, but needs clear changes",
    4: "good — close, minor changes only",
    5: "exactly how I would have done it",
}


@dataclass(frozen=True)
class Dimension:
    key: str
    title: str
    question: str
    low: str  # what a 1 looks like
    high: str  # what a 5 looks like


RUBRIC: dict[str, Dimension] = {
    d.key: d for d in (
        Dimension("style", "Similarity to my style",
                  "Overall, does this look like something I would have edited?",
                  "generic or clearly someone else's style", "indistinguishable from my edits"),
        Dimension("clip_choice", "Clip choice",
                  "Are these the moments I would have picked, trimmed where I would trim?",
                  "wrong or weak moments, bad in/out points", "the moments I would pick"),
        Dimension("pacing", "Pacing",
                  "Do shot lengths and rhythm match how I cut this kind of material?",
                  "far too fast/slow or monotonous", "my rhythm throughout"),
        Dimension("coherence", "Sequence / story coherence",
                  "Does the order make sense and tell the story the way I would?",
                  "confusing or random order", "the order I would choose"),
        Dimension("music", "Music synchronization",
                  "Do cuts and music fit together (skip if there is no music)?",
                  "cuts ignore the music", "cuts sit on the music like mine"),
        Dimension("transitions", "Transition / caption consistency",
                  "Are transitions (and captions, if any) used the way I use them?",
                  "transitions/captions I would never use", "consistent with my edits"),
    )
}


class RatingInput(BaseModel):
    """Validated rating values; unknown dimensions are rejected."""

    model_config = ConfigDict(extra="forbid")

    scores: dict[str, int]
    corrections_needed: int | None = Field(default=None, ge=0)
    rater: str | None = None
    comment: str | None = None

    @field_validator("scores")
    @classmethod
    def _check_scores(cls, scores: dict[str, int]) -> dict[str, int]:
        unknown = sorted(set(scores) - set(RUBRIC))
        if unknown:
            raise ValueError(f"unknown rubric dimension(s): {', '.join(unknown)} "
                             f"(use {', '.join(RUBRIC)})")
        bad = {k: v for k, v in scores.items() if not 1 <= v <= 5}
        if bad:
            raise ValueError(f"scores must be 1-5: {bad}")
        if not scores:
            raise ValueError("at least one rubric score is required")
        return scores


def rubric_markdown(plan: EditPlan) -> str:
    """A fill-in rating sheet for one plan. The condition is omitted to keep rating blind."""
    v1, v2, m1 = (len(plan.track_clips(t)) for t in (Track.V1, Track.V2, Track.M1))
    lines = [
        f"# Rating sheet — plan {plan.id}",
        "",
        f"Program {plan.program_duration:.1f}s (target {plan.target_duration_seconds:.1f}s), "
        f"{v1} main clip(s), {v2} cutaway(s), {m1} music clip(s).",
        "",
        "Watch the draft (`ave render " + plan.id + "`) or open it in your editor, then rate "
        "each dimension 1-5. Rate it against how *you* would cut this footage, not against "
        "a general idea of a good video.",
        "",
        "## Scale",
        "",
    ]
    lines += [f"- **{k}** — {v}" for k, v in SCALE.items()]
    for d in RUBRIC.values():
        lines += [
            "",
            f"## {d.title} (`{d.key}`)",
            "",
            d.question,
            "",
            f"1 = {d.low}; 5 = {d.high}",
            "",
            "Score: [ ] 1  [ ] 2  [ ] 3  [ ] 4  [ ] 5" + ("  [ ] n/a" if d.key == "music"
                                                          else ""),
        ]
    lines += [
        "",
        "## Corrections needed",
        "",
        "How many individual changes (remove, replace, trim, move, change transition) would "
        "you make before you would publish this?",
        "",
        "Count: ____",
        "",
        "## Comment",
        "",
        "",
        "## Record the rating",
        "",
        "```",
        f"ave eval rate {plan.id} --style N --clip-choice N --pacing N --coherence N "
        "--music N --transitions N --corrections N [--rater NAME] [--comment TEXT]",
        "```",
    ]
    return "\n".join(lines) + "\n"


def record_rating(
    ws: Workspace,
    plan: EditPlan,
    scores: dict[str, int],
    *,
    corrections_needed: int | None = None,
    rater: str | None = None,
    comment: str | None = None,
) -> RatingRecord:
    data = RatingInput(scores=scores, corrections_needed=corrections_needed, rater=rater,
                       comment=comment)
    record = RatingRecord(
        id=new_id("rating"),
        edit_plan_id=plan.id,
        condition=condition_of(plan.planner.conditions),
        rater=data.rater,
        scores=data.scores,
        corrections_needed=data.corrections_needed,
        comment=data.comment,
    )
    ws.repo.save(record)
    return record


class DimensionSummary(BaseModel):
    n: int
    mean: float | None = None


class RatingSummary(BaseModel):
    condition: str
    ratings: int
    plans: int
    dimensions: dict[str, DimensionSummary] = Field(default_factory=dict)
    corrections_needed: DimensionSummary
    note: str | None = None


def summarize_ratings(ratings: list[RatingRecord]) -> dict[str, RatingSummary]:
    """Mean score per dimension and mean corrections per condition, with sample sizes."""
    by_cond: dict[str, list[RatingRecord]] = defaultdict(list)
    for r in ratings:
        by_cond[r.condition or "unknown"].append(r)
    order = [c for c in CONDITIONS if c in by_cond] + sorted(set(by_cond) - set(CONDITIONS))
    out: dict[str, RatingSummary] = {}
    for cond in order:
        recs = by_cond[cond]
        dims = {}
        for key in RUBRIC:
            values = [r.scores[key] for r in recs if key in r.scores]
            dims[key] = DimensionSummary(n=len(values),
                                         mean=sum(values) / len(values) if values else None)
        corr = [r.corrections_needed for r in recs if r.corrections_needed is not None]
        plans = len({r.edit_plan_id for r in recs})
        out[cond] = RatingSummary(
            condition=cond, ratings=len(recs), plans=plans, dimensions=dims,
            corrections_needed=DimensionSummary(n=len(corr),
                                                mean=sum(corr) / len(corr) if corr else None),
            note=insufficient(plans) if plans < MIN_N_FOR_CI else None,
        )
    return out


def ratings_markdown(summary: dict[str, RatingSummary]) -> str:
    if not summary:
        return "No ratings recorded yet. Use `ave eval rubric PLAN_ID` and `ave eval rate`.\n"
    conds = list(summary)
    lines = [
        "# Creator ratings by condition",
        "",
        "Mean of 1-5 scores (n ratings). Subjective ratings are reported separately from "
        "the objective similarity metrics; small samples are flagged.",
        "",
        "| dimension | " + " | ".join(conds) + " |",
        "| --- | " + " | ".join("---" for _ in conds) + " |",
    ]

    def cell(d: DimensionSummary) -> str:
        return "—" if d.mean is None else f"{d.mean:.2f} (n={d.n})"

    for key, dim in RUBRIC.items():
        lines.append(f"| {dim.title} | " + " | ".join(cell(summary[c].dimensions[key])
                                                      for c in conds) + " |")
    lines.append("| corrections needed (count) | "
                 + " | ".join(cell(summary[c].corrections_needed) for c in conds) + " |")
    lines.append("| plans rated | " + " | ".join(str(summary[c].plans) for c in conds) + " |")
    notes = [f"- {c}: {s.note}" for c, s in summary.items() if s.note]
    if notes:
        lines += ["", *notes]
    return "\n".join(lines) + "\n"
