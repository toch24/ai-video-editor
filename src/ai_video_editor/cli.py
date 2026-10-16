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
