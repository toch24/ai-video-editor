"""Command-line interface: ``ave``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click

from ai_video_editor.config import load_settings
from ai_video_editor.domain.models import Project
from ai_video_editor.errors import EditorError
from ai_video_editor.tools import run_checks
from ai_video_editor.workspace import Workspace, normalize_path


class Context:
    def __init__(self, data_dir: Path | None, outputs_dir: Path | None):
        settings = load_settings()
        updates: dict[str, Any] = {}
        if data_dir is not None:
            updates["data_dir"] = data_dir
        if outputs_dir is not None:
            updates["outputs_dir"] = outputs_dir
        self.settings = settings.model_copy(update=updates)
        self._ws: Workspace | None = None

    @property
    def ws(self) -> Workspace:
        if self._ws is None:
            self._ws = Workspace(self.settings)
        return self._ws


pass_ctx = click.make_pass_decorator(Context)


def echo_json(data: Any) -> None:
    click.echo(json.dumps(data, indent=2, default=str))


@click.group()
@click.option("--data-dir", type=click.Path(path_type=Path), help="Catalog/cache directory.")
@click.option("--outputs-dir", type=click.Path(path_type=Path), help="Render/export directory.")
@click.version_option(package_name="ai-video-editor")
@click.pass_context
def cli(ctx: click.Context, data_dir: Path | None, outputs_dir: Path | None) -> None:
    """Personal AI video editor: learn a creator's editing patterns, apply them to new footage."""
    ctx.obj = Context(data_dir, outputs_dir)


# ---------------------------------------------------------------------- doctor


@cli.command()
@pass_ctx
def doctor(c: Context) -> None:
    """Check required tools and optional capabilities."""
    failed_required = False
    for check in run_checks(c.settings):
        mark = "ok " if check.ok else ("ERR" if check.required else "-- ")
        if check.required and not check.ok:
            failed_required = True
        click.echo(f"[{mark}] {check.name}: {check.detail}")
    if failed_required:
        raise SystemExit(1)


# ---------------------------------------------------------------------- projects


@cli.group()
def project() -> None:
    """Create and inspect projects."""


@project.command("create")
@click.argument("name")
@click.option("--media-root", "media_roots", multiple=True, type=click.Path(path_type=Path),
              help="Folder whose files this project may read. Repeatable.")
@click.option("--tag", "tags", multiple=True,
              help="Free-form content label (e.g. travel, vlog, film). Repeatable.")
@click.option("--description")
@click.option("--footage-complete", is_flag=True,
              help="All raw footage the creator had for this project is included.")
@pass_ctx
def project_create(
    c: Context, name: str, media_roots: tuple[Path, ...], tags: tuple[str, ...],
    description: str | None, footage_complete: bool,
) -> None:
    """Create a project."""
    from ai_video_editor.domain.common import new_id

    if c.ws.repo.list(Project, name=name):
        raise EditorError(f"a project named '{name}' already exists")
    proj = Project(
        id=new_id("proj"),
        name=name,
        content_tags=sorted({t.strip().lower() for t in tags if t.strip()}),
        description=description,
        media_roots=[str(normalize_path(p)) for p in media_roots],
        footage_complete=footage_complete,
    )
    c.ws.repo.save(proj)
    click.echo(f"created project {proj.id} ({proj.name})")


@project.command("list")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def project_list(c: Context, as_json: bool) -> None:
    """List projects."""
    projects = c.ws.repo.list(Project)
    if as_json:
        echo_json([p.model_dump(mode="json") for p in projects])
        return
    for p in projects:
        tags = ",".join(p.content_tags) or "-"
        click.echo(f"{p.id}  {p.name}  tags={tags}  roots={len(p.media_roots)}")


# ---------------------------------------------------------------------- ingest / analyze

ROLE_CHOICES = click.Choice(["footage", "music", "reference_render", "other"])


@cli.command()
@click.argument("project_ref")
@click.argument("target", type=click.Path(exists=True, path_type=Path))
@click.option("--role", type=ROLE_CHOICES, help="Role for all files (default: by extension).")
@click.option("--no-recursive", is_flag=True)
@pass_ctx
def ingest(c: Context, project_ref: str, target: Path, role: str | None,
           no_recursive: bool) -> None:
    """Catalog media files from TARGET (a folder or file) into a project."""
    from ai_video_editor.domain.models import MediaRole
    from ai_video_editor.ingest.inventory import ingest_path

    proj = c.ws.project(project_ref)
    report = ingest_path(
        c.ws, proj, target, role=MediaRole(role) if role else None, recursive=not no_recursive
    )
    for warning in report.warnings:
        click.echo(f"note: {warning}")
    for path in report.unreadable:
        click.echo(f"unreadable: {path}", err=True)
    for path in report.duplicates:
        click.echo(f"duplicate: {path}")
    click.echo(report.summary())


@cli.command()
@click.argument("project_ref")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def assets(c: Context, project_ref: str, as_json: bool) -> None:
    """List catalogued media and analysis status."""
    proj = c.ws.project(project_ref)
    items = c.ws.assets(proj.id)
    if as_json:
        echo_json([a.model_dump(mode="json") for a in items])
        return
    for a in items:
        stages = " ".join(f"{k}:{v.status.value}" for k, v in a.analysis.items())
        dur = f"{a.duration_seconds:.1f}s" if a.duration_seconds else "?"
        click.echo(
            f"{a.id}  {a.role.value:16} {a.status.value:10} {dur:>8}  {a.filename}  {stages}"
        )


@cli.command()
@click.argument("project_ref")
@click.option("--stage", "stages", multiple=True,
              type=click.Choice(["segments", "visual", "transcript", "audio"]))
@click.option("--force", is_flag=True, help="Re-run stages even if cached.")
@click.option("--asset", "asset_ids", multiple=True)
@pass_ctx
def analyze(c: Context, project_ref: str, stages: tuple[str, ...], force: bool,
            asset_ids: tuple[str, ...]) -> None:
    """Run analysis stages (cached and resumable)."""
    from ai_video_editor.analysis.pipeline import AnalysisPipeline

    proj = c.ws.project(project_ref)
    pipeline = AnalysisPipeline(c.ws, progress=lambda m: click.echo(f"  {m}"))
    report = pipeline.analyze_project(
        proj, stages=list(stages) or None, force=force, asset_ids=list(asset_ids) or None
    )
    for name, errs in report.errors.items():
        for stage, err in errs.items():
            click.echo(f"{name} [{stage}]: {err}", err=True)
    click.echo(", ".join(f"{k}={v}" for k, v in sorted(report.counts().items())) or "nothing to do")


@cli.command()
@click.argument("project_ref")
@click.option("--asset", "asset_id")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def shots(c: Context, project_ref: str, asset_id: str | None, as_json: bool) -> None:
    """List detected shots."""
    from ai_video_editor.domain.models import Shot

    proj = c.ws.project(project_ref)
    items = c.ws.repo.list(Shot, project_id=proj.id)
    if asset_id:
        items = [s for s in items if s.media_asset_id == asset_id]
    if as_json:
        echo_json([s.model_dump(mode="json") for s in items])
        return
    for s in items:
        q = s.quality
        qtxt = f"sharp={q.sharpness:.0f} motion={q.motion:.3f}" if q and q.sharpness else ""
        speech = f"speech={s.speech_ratio:.2f}" if s.speech_ratio is not None else ""
        click.echo(f"{s.id}  {s.source_start_seconds:8.2f}-{s.source_end_seconds:8.2f}  "
                   f"{qtxt} {speech}  {(s.transcript_text or '')[:60]}")


def main() -> None:
    try:
        cli(standalone_mode=False)
    except click.exceptions.Abort:
        click.echo("aborted", err=True)
        sys.exit(1)
    except click.ClickException as exc:
        exc.show()
        sys.exit(exc.exit_code)
    except EditorError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(2)
    except SystemExit:
        raise


if __name__ == "__main__":
    main()
