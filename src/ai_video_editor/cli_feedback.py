"""CLI commands for Milestone 7: corrections, plan diffs, NLE re-import, learned preferences.

``register(cli)`` adds ``plan edit``, ``plan diff``, the ``feedback`` group and
``profile learn`` to the main ``ave`` group (creating a group if it does not exist yet).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click

from ai_video_editor.cli import Context, echo_json, pass_ctx
from ai_video_editor.domain.plan import EditPlan
from ai_video_editor.errors import EditorError


def _group(cli: click.Group, name: str, help_text: str) -> click.Group:
    existing = cli.commands.get(name)
    if isinstance(existing, click.Group):
        return existing
    if existing is not None:
        raise RuntimeError(f"'{name}' is already a command, not a group")
    group = click.Group(name=name, help=help_text)
    cli.add_command(group)
    return group


def _print_revision(c: Context, revised: EditPlan, n_events: int,
                    warnings: list[str]) -> None:
    from ai_video_editor.feedback.corrections import ALREADY_APPLIED
    from ai_video_editor.planning.service import plan_summary

    click.echo(plan_summary(revised))  # includes the revision's warnings
    repeat = [w for w in warnings if w.startswith(ALREADY_APPLIED)]
    if repeat:  # idempotent re-apply: say so instead of claiming new feedback
        click.echo(repeat[0])
        return
    click.echo(f"recorded {n_events} feedback event(s)")
    click.echo(f"saved revision {revised.id} (parent {revised.parent_plan_id}) -> "
               f"{c.ws.output_path('plans', f'{revised.id}.json')}")


def register(cli: click.Group) -> None:
    plan = _group(cli, "plan", "Create, inspect and validate edit plans.")
    profile = _group(cli, "profile", "Build and inspect creator profiles.")
    feedback = _group(cli, "feedback", "Record corrections and learn from them.")

    @plan.command("edit")
    @click.argument("plan_id")
    @click.option("--keep", multiple=True, metavar="CLIP", help="Mark a clip as good.")
    @click.option("--reject", multiple=True, metavar="CLIP", help="Remove a clip.")
    @click.option("--trim", multiple=True, metavar="CLIP:IN:OUT",
                  help="New source in/out seconds, e.g. c003:1.2:3.4 (empty keeps a side).")
    @click.option("--move", multiple=True, metavar="CLIP:INDEX",
                  help="Move a V1 clip to a 0-based position, e.g. c004:0.")
    @click.option("--replace", multiple=True, metavar="CLIP:CANDIDATE",
                  help="Replace with a search candidate, e.g. c005:vi_asset_x_0.")
    @click.option("--transition", multiple=True, metavar="CLIP:TYPE[:SECONDS]",
                  help="cut, crossfade or dip_to_black, e.g. c006:crossfade:0.5.")
    @click.option("--speed", multiple=True, metavar="CLIP:SPEED", help="e.g. c007:1.5.")
    @click.option("--note", help="Why: stored with every event.")
    @pass_ctx
    def plan_edit(c: Context, plan_id: str, keep: tuple[str, ...], reject: tuple[str, ...],
                  trim: tuple[str, ...], move: tuple[str, ...], replace: tuple[str, ...],
                  transition: tuple[str, ...], speed: tuple[str, ...],
                  note: str | None) -> None:
        """Correct a plan; saves a new revision and records feedback."""
        from ai_video_editor.feedback.corrections import apply_corrections, parse_cli_ops

        original = c.ws.repo.get(EditPlan, plan_id)
        ops = parse_cli_ops(reject, keep, trim, move, replace, transition, speed, note)
        revised, events, warnings = apply_corrections(c.ws, original, ops, source="cli",
                                                      explanation=note)
        _print_revision(c, revised, len(events), warnings)

    @plan.command("diff")
    @click.argument("plan_a")
    @click.argument("plan_b")
    @click.option("--json", "as_json", is_flag=True)
    @pass_ctx
    def plan_diff(c: Context, plan_a: str, plan_b: str, as_json: bool) -> None:
        """Compare plan B against plan A, such as a revision against its original."""
        from ai_video_editor.feedback.diff import diff_plans

        diff = diff_plans(c.ws.repo.get(EditPlan, plan_a), c.ws.repo.get(EditPlan, plan_b))
        if as_json:
            click.echo(diff.model_dump_json(indent=2))
        else:
            click.echo(diff.summary)

    @feedback.command("apply")
    @click.argument("plan_id")
    @click.argument("corrections", type=click.Path(exists=True, dir_okay=False,
                                                   path_type=Path))
    @pass_ctx
    def feedback_apply(c: Context, plan_id: str, corrections: Path) -> None:
        """Apply a corrections JSON file (see 'feedback template') to a plan."""
        from ai_video_editor.feedback.corrections import CorrectionSet, apply_correction_set

        original = c.ws.repo.get(EditPlan, plan_id)
        revised, events, warnings = apply_correction_set(
            c.ws, original, CorrectionSet.load(corrections))
        _print_revision(c, revised, len(events), warnings)

    @feedback.command("template")
    @click.argument("plan_id")
    @click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
                  help="Where to write (default: next to the plan JSON).")
    @click.option("--force", is_flag=True, help="Overwrite an existing file.")
    @pass_ctx
    def feedback_template(c: Context, plan_id: str, output: Path | None, force: bool) -> None:
        """Write an example corrections file for a plan, using its real clip ids."""
        from ai_video_editor.feedback.corrections import correction_template

        p = c.ws.repo.get(EditPlan, plan_id)
        # A user-chosen file is confined like render/export outputs (never the catalog).
        path = c.ws.ensure_output_path(output) if output else c.ws.output_path(
            "plans", f"{p.id}.corrections.json")
        if path.exists() and not force:
            raise EditorError(f"{path} exists; use --force to overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(correction_template(p), indent=2) + "\n", encoding="utf-8")
        click.echo(f"wrote {path}")
        click.echo(f"edit it, then run: ave feedback apply {p.id} {path}")

    @feedback.command("import-timeline")
    @click.argument("plan_id")
    @click.argument("path", type=click.Path(exists=True, path_type=Path))
    @click.option("--rate", type=float, help="Frame rate for EDL (default: the plan's fps).")
    @click.option("--sequence", help="Sequence name when the file has several.")
    @click.option("--note", help="Why: stored with every event.")
    @pass_ctx
    def feedback_import_timeline(c: Context, plan_id: str, path: Path, rate: float | None,
                                 sequence: str | None, note: str | None) -> None:
        """Re-import an exported plan after editing it in Premiere/Resolve/Final Cut."""
        from ai_video_editor.feedback.diff import import_edited_timeline

        original = c.ws.repo.get(EditPlan, plan_id)
        result = import_edited_timeline(c.ws, original, path, rate=rate, sequence=sequence,
                                        explanation=note)
        from ai_video_editor.feedback.corrections import ALREADY_APPLIED

        click.echo(result.diff.summary)
        repeat = [w for w in result.warnings if w.startswith(ALREADY_APPLIED)]
        if repeat:
            click.echo(repeat[0])
            return
        click.echo(f"recorded {len(result.events)} feedback event(s)")
        click.echo(f"saved revision {result.plan.id} (parent {original.id})")

    @feedback.command("list")
    @click.option("--plan", "plan_id", help="Only events recorded against this plan.")
    @click.option("--json", "as_json", is_flag=True)
    @pass_ctx
    def feedback_list(c: Context, plan_id: str | None, as_json: bool) -> None:
        """List recorded feedback events."""
        from ai_video_editor.domain.models import FeedbackEvent

        filters: dict[str, Any] = {"edit_plan_id": plan_id} if plan_id else {}
        events = sorted(c.ws.repo.list(FeedbackEvent, **filters),
                        key=lambda e: (e.created_at, e.id))
        if as_json:
            echo_json([e.model_dump(mode="json") for e in events])
            return
        if not events:
            click.echo("no feedback events")
        for e in events:
            detail = e.context.get("diff_detail") or e.explanation or ""
            click.echo(f"{e.id}  {e.created_at:%Y-%m-%d %H:%M}  {e.event_type.value:<10} "
                       f"{e.clip_id or '-':<6} {e.edit_plan_id} -> {e.revised_plan_id or '-'} "
                       f"[{e.source}] {detail}"[:220])

    @profile.command("learn")
    @click.argument("name")
    @click.option("--json", "as_json", is_flag=True)
    @pass_ctx
    def profile_learn(c: Context, name: str, as_json: bool) -> None:
        """New profile version with preferences re-learned from all feedback."""
        from ai_video_editor.feedback.preferences import update_profile_from_feedback

        prof = update_profile_from_feedback(c.ws, name)
        if as_json:
            echo_json(prof.adjustments.model_dump(mode="json"))
            return
        click.echo(f"profile {prof.name} v{prof.version} ({prof.id}), parent "
                   f"{prof.parent_profile_id}")
        adj = prof.adjustments
        if adj.duration_scale:
            s = adj.duration_scale
            click.echo(f"  shot length scale x{s.value:.3f} (n={s.n}, {s.confidence.value} "
                       "confidence)")
        for kind, stat in sorted(adj.transition_bias.items()):
            click.echo(f"  {kind} rate {stat.value:+.3f} (n={stat.n}, "
                       f"{stat.confidence.value} confidence)")
        for note in adj.notes:
            click.echo(f"  note: {note}")
