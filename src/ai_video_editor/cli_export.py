"""``ave export``: hand an edit plan to an NLE (Resolve, Premiere, Final Cut)."""

from __future__ import annotations

import re
from pathlib import Path

import click

from ai_video_editor.cli import Context, pass_ctx
from ai_video_editor.errors import PlanValidationError
from ai_video_editor.timeline.export import EXPORT_FORMATS, FORMAT_INFO, export_plan

SAFE_PLAN_ID = re.compile(r"[A-Za-z0-9_-]+")


class _ExportGroup(click.Group):
    """``ave export PLAN_ID`` and ``ave export formats`` under one name.

    Anything that is not a subcommand is treated as a plan id for ``run``.
    """

    def resolve_command(self, ctx: click.Context, args: list[str]):
        if args and args[0] not in self.commands:
            return "run", self.commands["run"], args
        return super().resolve_command(ctx, args)


@click.group("export", cls=_ExportGroup, invoke_without_command=True,
             context_settings={"ignore_unknown_options": False})
@click.pass_context
def export_group(ctx: click.Context) -> None:
    """Export a plan for an NLE: `ave export PLAN_ID`; `ave export formats` lists targets."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@export_group.command("run", hidden=True)
@click.argument("plan_id")
@click.option("--format", "fmt", type=click.Choice(sorted(EXPORT_FORMATS)), default="otio",
              show_default=True, help="Target interchange format (see `ave export formats`).")
@click.option("--output", type=click.Path(path_type=Path),
              help="Destination file (must stay inside the outputs/data dirs).")
@pass_ctx
def export_run(c: Context, plan_id: str, fmt: str, output: Path | None) -> None:
    """Write PLAN_ID (a stored plan id or a plan JSON file) as an NLE timeline."""
    from ai_video_editor.domain.plan import EditPlan
    from ai_video_editor.planning.service import load_plan_file, plan_profile
    from ai_video_editor.planning.validation import validate_plan

    plan = load_plan_file(Path(plan_id)) if Path(plan_id).is_file() \
        else c.ws.repo.get(EditPlan, plan_id)
    # A plan file is untrusted input: its id names output files and its clips name media,
    # so it must pass the same catalog/project/roots checks as a render before anything
    # is written.
    if not SAFE_PLAN_ID.fullmatch(plan.id):
        raise PlanValidationError(f"plan id '{plan.id}' may only contain letters, digits, "
                                  "'_' and '-'")
    report = validate_plan(c.ws, plan, profile=plan_profile(c.ws, plan))
    if not report.ok:
        raise PlanValidationError(f"plan {plan.id} is invalid: " + "; ".join(report.errors),
                                  report.errors)
    path, warnings = export_plan(c.ws, plan, fmt, output)
    click.echo(f"exported {path}")
    for w in warnings:
        click.echo(f"warning: {w}")


@export_group.command("formats")
def export_formats() -> None:
    """List export formats, the NLEs that import them and what each keeps."""
    for name, (_, suffix) in EXPORT_FORMATS.items():
        nle, keeps = FORMAT_INFO[name]
        click.echo(f"{name:<9} {suffix:<9} {nle}")
        click.echo(f"{'':<19} keeps: {keeps}")


def register(cli: click.Group) -> None:
    cli.add_command(export_group)
