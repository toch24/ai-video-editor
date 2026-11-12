"""``ave eval``: leave-one-out evaluation, rating sheets and creator ratings.

Registered by ``cli.py`` through ``register(cli)``.
"""

from __future__ import annotations

import hashlib

import click

from ai_video_editor.cli import Context, echo_json, pass_ctx


def default_run_id(holdouts: list[str], conditions: list[str], tags: list[str],
                   planner: str) -> str:
    """Readable, argument-derived id; a timestamp keeps repeated runs distinct."""
    from ai_video_editor.domain.common import utcnow

    digest = hashlib.sha1("|".join([*sorted(holdouts), *conditions, *sorted(tags), planner])
                          .encode()).hexdigest()[:8]
    return f"eval_{digest}_{utcnow():%Y%m%d%H%M%S}"


@click.group("eval")
def eval_group() -> None:
    """Evaluate plans against held-out creator edits and record creator ratings."""


@eval_group.command("run")
@click.option("--holdout", "holdouts", multiple=True, required=True,
              help="Reference timeline id to hold out and re-plan. Repeatable.")
@click.option("--tag", "tags", multiple=True,
              help="Scope the leave-one-out profiles to these project tags. Repeatable. "
                   "Default: each held-out project's own tags.")
@click.option("--unscoped", is_flag=True,
              help="Build the leave-one-out profiles from every other timeline, ignoring tags.")
@click.option("--condition", "conditions", multiple=True,
              type=click.Choice(["baseline", "statistics", "retrieval", "corrections"]),
              help="Conditions to run (default: all four). Repeatable.")
@click.option("--planner", type=click.Choice(["baseline", "llm"]), default="baseline",
              show_default=True)
@click.option("--corrections-profile",
              help="Profile whose correction history the 'corrections' condition uses "
                   "(default: the profile with the most recorded corrections).")
@click.option("--run-id", help="Explicit run id (must be new).")
@click.option("--json", "as_json", is_flag=True, help="Print the summary as JSON.")
@pass_ctx
def eval_run(c: Context, holdouts: tuple[str, ...], tags: tuple[str, ...], unscoped: bool,
             conditions: tuple[str, ...], planner: str, corrections_profile: str | None,
             run_id: str | None, as_json: bool) -> None:
    """Re-plan held-out projects under each condition and compare with the creator's edit."""
    from ai_video_editor.evaluation.harness import (
        ALL_CONDITIONS,
        render_report,
        run_evaluation,
        write_report,
    )
    from ai_video_editor.style.profile_builder import resolve_profile

    if unscoped and tags:
        raise click.UsageError("--unscoped and --tag are mutually exclusive")
    conds = list(conditions) or list(ALL_CONDITIONS)
    scope: list[str] | None = [] if unscoped else (list(tags) or None)
    run_id = run_id or default_run_id(list(holdouts), conds,
                                      ["*"] if unscoped else list(tags), planner)
    source = resolve_profile(c.ws, corrections_profile) if corrections_profile else None
    run = run_evaluation(c.ws, holdout_timeline_ids=list(holdouts), run_id=run_id,
                         scope_tags=scope, conditions=conds,
                         planner="llm" if planner == "llm" else "baseline",
                         corrections_profile=source)
    summary = run.summary()
    text = render_report(run.records, summary)
    path = write_report(c.ws, run.run_id, text)
    if as_json:
        echo_json({"run_id": run.run_id, "report": str(path),
                   "summary": summary.model_dump(mode="json")})
        return
    click.echo(text)
    click.echo(f"report saved to {path}")


@eval_group.command("report")
@click.argument("run_id")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def eval_report(c: Context, run_id: str, as_json: bool) -> None:
    """Show the report of an earlier evaluation run."""
    from ai_video_editor.evaluation.harness import load_run, render_report, summarize

    records = load_run(c.ws, run_id)
    summary = summarize(records)
    if as_json:
        echo_json(summary.model_dump(mode="json"))
        return
    click.echo(render_report(records, summary))


@eval_group.command("rubric")
@click.argument("plan_id")
@pass_ctx
def eval_rubric(c: Context, plan_id: str) -> None:
    """Write a blind rating sheet for a plan next to its JSON."""
    from ai_video_editor.domain.plan import EditPlan
    from ai_video_editor.evaluation.rubric import rubric_markdown

    plan = c.ws.repo.get(EditPlan, plan_id)
    path = c.ws.output_path("plans", f"{plan.id}.rubric.md")
    path.write_text(rubric_markdown(plan), encoding="utf-8")
    click.echo(f"rating sheet: {path}")


@eval_group.command("rate")
@click.argument("plan_id")
@click.option("--style", type=click.IntRange(1, 5), help="Similarity to my style (1-5).")
@click.option("--clip-choice", type=click.IntRange(1, 5), help="Clip choice (1-5).")
@click.option("--pacing", type=click.IntRange(1, 5), help="Pacing (1-5).")
@click.option("--coherence", type=click.IntRange(1, 5), help="Sequence/story coherence (1-5).")
@click.option("--music", type=click.IntRange(1, 5),
              help="Music synchronization (1-5); omit when there is no music.")
@click.option("--transitions", type=click.IntRange(1, 5),
              help="Transition/caption consistency (1-5).")
@click.option("--corrections", type=click.IntRange(min=0),
              help="Number of corrections needed before publishing.")
@click.option("--rater")
@click.option("--comment")
@pass_ctx
def eval_rate(c: Context, plan_id: str, style: int | None, clip_choice: int | None,
              pacing: int | None, coherence: int | None, music: int | None,
              transitions: int | None, corrections: int | None, rater: str | None,
              comment: str | None) -> None:
    """Record a creator rating for a plan."""
    from pydantic import ValidationError

    from ai_video_editor.domain.plan import EditPlan
    from ai_video_editor.evaluation.rubric import record_rating

    plan = c.ws.repo.get(EditPlan, plan_id)
    given = {"style": style, "clip_choice": clip_choice, "pacing": pacing,
             "coherence": coherence, "music": music, "transitions": transitions}
    scores = {k: v for k, v in given.items() if v is not None}
    try:
        record = record_rating(c.ws, plan, scores, corrections_needed=corrections, rater=rater,
                               comment=comment)
    except ValidationError as exc:
        raise click.UsageError(exc.errors()[0]["msg"]) from exc
    click.echo(f"recorded rating {record.id} for {plan.id} (condition {record.condition})")


@eval_group.command("ratings")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def eval_ratings(c: Context, as_json: bool) -> None:
    """Summarize creator ratings by condition."""
    from ai_video_editor.evaluation.rubric import ratings_markdown, summarize_ratings
    from ai_video_editor.storage.records import RatingRecord

    summary = summarize_ratings(c.ws.repo.list(RatingRecord))
    if as_json:
        echo_json({k: v.model_dump(mode="json") for k, v in summary.items()})
        return
    click.echo(ratings_markdown(summary))


def register(cli: click.Group) -> None:
    cli.add_command(eval_group)
