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


# ---------------------------------------------------------------------- timelines


@cli.group()
def timeline() -> None:
    """Import and inspect reference timelines."""


@timeline.command("inspect")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--rate", type=float, help="Frame rate (required for EDL).")
@click.option("--sequence", help="Sequence name when the file has several.")
def timeline_inspect(path: Path, rate: float | None, sequence: str | None) -> None:
    """Report what a timeline file contains without importing it."""
    from ai_video_editor.timeline.importer import inspect_timeline

    echo_json(inspect_timeline(path, rate=rate, sequence=sequence))


@timeline.command("import")
@click.argument("project_ref")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--rate", type=float, help="Frame rate for EDL (default: footage frame rate).")
@click.option("--sequence")
@click.option("--render", "render_asset_id", help="Asset id of this edit's final render.")
@pass_ctx
def timeline_import(c: Context, project_ref: str, path: Path, rate: float | None,
                    sequence: str | None, render_asset_id: str | None) -> None:
    """Import an editor timeline (.otio, FCP7 .xml, .fcpxml, .edl) as a reference edit."""
    from ai_video_editor.timeline.importer import import_timeline

    proj = c.ws.project(project_ref)
    report = import_timeline(c.ws, proj, path, rate=rate, sequence=sequence,
                             render_asset_id=render_asset_id)
    click.echo(f"imported {report.timeline.id}: {report.summary()}")
    for warning in report.timeline.warnings:
        click.echo(f"  warning: {warning}")


@timeline.command("add-render")
@click.argument("project_ref")
@click.argument("asset_id")
@pass_ctx
def timeline_add_render(c: Context, project_ref: str, asset_id: str) -> None:
    """Use a finished video (role reference_render) as a limited, rendered-only reference."""
    from ai_video_editor.domain.models import MediaAsset
    from ai_video_editor.timeline.importer import import_rendered_reference

    proj = c.ws.project(project_ref)
    report = import_rendered_reference(c.ws, proj, c.ws.repo.get(MediaAsset, asset_id))
    click.echo(f"imported {report.timeline.id}: {report.summary()}")
    for warning in report.timeline.warnings:
        click.echo(f"  warning: {warning}")


@timeline.command("list")
@click.argument("project_ref", required=False)
@pass_ctx
def timeline_list(c: Context, project_ref: str | None) -> None:
    """List reference timelines."""
    from ai_video_editor.domain.models import ReferenceTimeline

    filters = {"project_id": c.ws.project(project_ref).id} if project_ref else {}
    for t in c.ws.repo.list(ReferenceTimeline, **filters):
        click.echo(f"{t.id}  {t.name}  {t.source_format}  {t.provenance.value}  "
                   f"{t.duration_seconds or 0:.1f}s  {t.import_status.value}")


@timeline.command("show")
@click.argument("timeline_id")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def timeline_show(c: Context, timeline_id: str, as_json: bool) -> None:
    """Show a timeline's edit decisions."""
    from ai_video_editor.domain.models import EditDecision, ReferenceTimeline

    t = c.ws.repo.get(ReferenceTimeline, timeline_id)
    decisions = c.ws.repo.list(EditDecision, reference_timeline_id=t.id)
    if as_json:
        echo_json({"timeline": t.model_dump(mode="json"),
                   "decisions": [d.model_dump(mode="json") for d in decisions]})
        return
    for d in sorted(decisions, key=lambda d: (d.track_kind.value, d.track_index,
                                              d.timeline_start_seconds)):
        trans = d.transition_in.type.value if d.transition_in else "cut"
        click.echo(
            f"{d.track_kind.value[0].upper()}{d.track_index} "
            f"tl {d.timeline_start_seconds:7.2f}-{d.timeline_end_seconds:7.2f}  "
            f"src {d.source_start_seconds:7.2f}-{d.source_end_seconds:7.2f}  "
            f"x{d.speed:g} {trans:12} conf={d.mapping_confidence:.2f}  {d.source_name}"
        )


@timeline.command("remove")
@click.argument("timeline_id")
@pass_ctx
def timeline_remove(c: Context, timeline_id: str) -> None:
    """Delete an imported timeline and its decisions/examples."""
    from ai_video_editor.timeline.importer import remove_timeline

    remove_timeline(c.ws, timeline_id)
    click.echo(f"removed {timeline_id}")


# ---------------------------------------------------------------------- profiles


@cli.group()
def profile() -> None:
    """Build and inspect creator profiles."""


@profile.command("build")
@click.argument("name")
@click.option("--tag", "tags", multiple=True, help="Only use projects with this content tag.")
@click.option("--timeline", "timeline_ids", multiple=True, help="Use exactly these timelines.")
@click.option("--exclude", "exclude_ids", multiple=True, help="Leave out these timelines.")
@pass_ctx
def profile_build(c: Context, name: str, tags: tuple[str, ...], timeline_ids: tuple[str, ...],
                  exclude_ids: tuple[str, ...]) -> None:
    """Compute a new version of a creator profile from reference timelines."""
    from ai_video_editor.style.profile_builder import build_profile
    from ai_video_editor.style.report import profile_report

    prof = build_profile(c.ws, name, scope_tags=list(tags), timeline_ids=list(timeline_ids),
                         exclude_timeline_ids=list(exclude_ids))
    click.echo(profile_report(prof))
    click.echo(f"saved {prof.id} (version {prof.version})")


@profile.command("show")
@click.argument("ref")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def profile_show(c: Context, ref: str, as_json: bool) -> None:
    """Show a profile (by id, or the latest version of a name)."""
    from ai_video_editor.style.profile_builder import resolve_profile
    from ai_video_editor.style.report import profile_report

    prof = resolve_profile(c.ws, ref)
    if as_json:
        echo_json(prof.model_dump(mode="json"))
    else:
        click.echo(profile_report(prof))


@profile.command("list")
@click.option("--all", "show_all", is_flag=True,
              help="Also list leave-one-out profiles made by 'ave eval run'.")
@pass_ctx
def profile_list(c: Context, show_all: bool) -> None:
    """List profiles and versions."""
    from ai_video_editor.domain.profile import EVAL_PROFILE_PREFIX, CreatorProfile

    hidden = 0
    for p in c.ws.repo.list(CreatorProfile):
        if not show_all and p.name.startswith(EVAL_PROFILE_PREFIX):
            hidden += 1
            continue
        driver = p.statistics.inferred_driver.value if p.statistics.inferred_driver else "-"
        click.echo(f"{p.id}  {p.name} v{p.version}  scope={','.join(p.scope_tags) or 'all'}  "
                   f"timelines={p.statistics.timelines_analyzed}  driver={driver}")
    if hidden:
        click.echo(f"({hidden} evaluation profile(s) hidden; --all shows them)")


@profile.command("prefs")
@click.argument("name")
@click.option("--target-duration", type=float)
@click.option("--aspect", "aspect_ratio", help="e.g. 16:9, 9:16, 1:1, 2.39:1")
@click.option("--width", type=int)
@click.option("--height", type=int)
@click.option("--fps", type=float)
@click.option("--fit", type=click.Choice(["crop", "pad"]))
@click.option("--avoid-transition", "avoid", multiple=True,
              type=click.Choice(["crossfade", "dip_to_black"]))
@click.option("--captions/--no-captions", default=None)
@click.option("--burn-in-captions/--sidecar-captions", default=None)
@click.option("--loudness", "loudness", type=float, help="Target integrated LUFS.")
@click.option("--min-shot", type=float)
@click.option("--max-shot", type=float)
@click.option("--max-pause", "max_pause", type=float,
              help="Longest pause kept inside speech, in seconds; longer pauses are cut "
                   "with a jump cut.")
@click.option("--driver", type=click.Choice(["speech", "music", "visual", "mixed"]))
@click.option("--ordering", type=click.Choice(["chronological", "source", "script", "free"]))
@click.option("--notes")
@pass_ctx
def profile_prefs(c: Context, name: str, **values: Any) -> None:
    """Set explicit preferences (saved as a new profile version)."""
    from pydantic import ValidationError

    from ai_video_editor.domain.common import new_id, utcnow
    from ai_video_editor.domain.profile import ExplicitPreferences
    from ai_video_editor.style.profile_builder import latest_profile

    prof = latest_profile(c.ws, name)
    if prof is None:
        raise EditorError(f"profile '{name}' not found; run 'ave profile build {name}' first")
    data = prof.explicit_preferences.model_dump()
    mapping = {"target_duration": "target_duration_seconds", "loudness": "loudness_target_lufs",
               "min_shot": "min_shot_seconds", "max_shot": "max_shot_seconds",
               "max_pause": "max_pause_seconds",
               "avoid": "avoid_transitions", "burn_in_captions": "burn_in_captions"}
    for key, value in values.items():
        if value is None or value == ():
            continue
        data[mapping.get(key, key)] = list(value) if isinstance(value, tuple) else value
    try:
        prefs = ExplicitPreferences.model_validate(data)
    except ValidationError as exc:
        raise EditorError(f"invalid preference: {exc}") from exc
    new = prof.model_copy(update={
        "id": new_id("prof"), "version": prof.version + 1, "parent_profile_id": prof.id,
        "explicit_preferences": prefs,
        "updated_at": utcnow(),
    })
    c.ws.repo.save(new)
    click.echo(f"saved {new.id} (version {new.version})")


# ---------------------------------------------------------------------- search


@cli.command()
@click.argument("project_ref")
@click.argument("query", required=False, default="")
@click.option("--profile", "profile_ref", help="Rank with this creator profile's examples.")
@click.option("--kind", type=click.Choice(["speech", "visual"]))
@click.option("--limit", type=int, default=15)
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def search(c: Context, project_ref: str, query: str, profile_ref: str | None, kind: str | None,
           limit: int, as_json: bool) -> None:
    """Rank a project's footage by quality, relevance to QUERY and the creator's history."""
    from ai_video_editor.retrieval.candidates import CandidatePool, Ranker, load_examples
    from ai_video_editor.style.profile_builder import resolve_profile

    proj = c.ws.project(project_ref)
    prof = resolve_profile(c.ws, profile_ref) if profile_ref else None
    pool = CandidatePool(c.ws, proj)
    ranked = Ranker(c.ws, pool, examples=load_examples(c.ws, prof)).rank(query or None)
    if kind:
        ranked = [r for r in ranked if r.kind == kind]
    ranked = ranked[:limit]
    if as_json:
        echo_json([r.summary() for r in ranked])
        return
    if not ranked:
        click.echo("no candidates: ingest footage and run 'ave analyze' first")
    for r in ranked:
        snippet = (r.text or r.description)[:70]
        click.echo(f"{r.score:.3f}  {r.id}  {r.filename} {r.source_start:.1f}-{r.source_end:.1f}s"
                   f"  [{r.kind}]  {snippet}")
        click.echo(f"        {r.explanation}")


@cli.command()
@click.argument("project_ref")
@click.option("--force", is_flag=True)
@click.option("--limit", type=int, help="Describe at most this many shots.")
@pass_ctx
def describe(c: Context, project_ref: str, force: bool, limit: int | None) -> None:
    """Optional: describe shots with the configured vision-capable model."""
    from ai_video_editor.analysis.describe import describe_project
    from ai_video_editor.planning.providers import get_provider

    provider = get_provider(c.settings)
    if provider is None:
        raise EditorError("no model configured (AVE_LLM_PROVIDER); descriptions are optional")
    counts = describe_project(c.ws, c.ws.project(project_ref), provider, force=force,
                              limit=limit)
    click.echo(", ".join(f"{k}={v}" for k, v in counts.items()))


# ---------------------------------------------------------------------- plans


@cli.group()
def plan() -> None:
    """Create, inspect and validate edit plans."""


@plan.command("create")
@click.argument("project_ref")
@click.option("--target", "target", type=float, help="Target duration in seconds.")
@click.option("--tolerance", type=float, help="Allowed deviation in seconds.")
@click.option("--aspect", "aspect_ratio", help="16:9, 9:16, 1:1, 4:5, 2.39:1 ...")
@click.option("--music", "music", multiple=True, help="Music asset id (repeatable, in order).")
@click.option("--no-music", is_flag=True, help="No music, even if the project has some.")
@click.option("--driver", type=click.Choice(["speech", "music", "visual", "mixed"]))
@click.option("--ordering", type=click.Choice(["chronological", "source", "script", "free"]))
@click.option("--script", "script_path", type=click.Path(exists=True, path_type=Path),
              help="Script/outline text: assemble takes in script order.")
@click.option("--instructions", "-i", help="Brief, e.g. 'focus on the food market'.")
@click.option("--captions/--no-captions", default=None)
@click.option("--burn-in/--sidecar", "burn_in", default=None)
@click.option("--profile", "profile_ref", help="Profile id or name (default: best match).")
@click.option("--no-profile", is_flag=True, help="Ignore creator profiles (generic baseline).")
@click.option("--planner", type=click.Choice(["auto", "baseline", "llm"]), default="auto")
@click.option("--include-asset", "include", multiple=True)
@click.option("--exclude-asset", "exclude", multiple=True)
@click.option("--strict-duration/--no-strict-duration", default=True)
@click.option("--seed", type=int, default=0)
@pass_ctx
def plan_create(c: Context, project_ref: str, target: float | None, tolerance: float | None,
                aspect_ratio: str | None, music: tuple[str, ...], driver: str | None,
                ordering: str | None, script_path: Path | None, instructions: str | None,
                captions: bool | None, burn_in: bool | None, profile_ref: str | None,
                no_profile: bool, planner: str, include: tuple[str, ...],
                exclude: tuple[str, ...], strict_duration: bool, seed: int,
                no_music: bool) -> None:
    """Plan a draft edit of a project's footage."""
    from ai_video_editor.domain.profile import EditDriver, Ordering
    from ai_video_editor.planning.request import PlanRequest
    from ai_video_editor.planning.service import make_plan, plan_summary
    from ai_video_editor.style.profile_builder import resolve_profile

    proj = c.ws.project(project_ref)
    prof = resolve_profile(c.ws, profile_ref) if profile_ref else None
    request = PlanRequest(
        project_id=proj.id, profile_id=prof.id if prof else None,
        target_duration_seconds=target, duration_tolerance_seconds=tolerance,
        strict_duration=strict_duration, aspect_ratio=aspect_ratio, instructions=instructions,
        music_asset_ids=list(music), use_music=not no_music,
        driver=EditDriver(driver) if driver else None,
        ordering=Ordering(ordering) if ordering else None,
        script_path=str(script_path) if script_path else None, captions=captions,
        burn_in_captions=burn_in, include_asset_ids=list(include),
        exclude_asset_ids=list(exclude), seed=seed, use_profile=not no_profile,
    )
    result = make_plan(c.ws, request, planner=planner)  # type: ignore[arg-type]
    click.echo(plan_summary(result.plan))
    for note in result.plan.notes:
        click.echo(f"  note: {note}")
    click.echo(f"saved {result.plan.id} -> {result.json_path}")


@plan.command("show")
@click.argument("plan_id")
@click.option("--json", "as_json", is_flag=True)
@pass_ctx
def plan_show(c: Context, plan_id: str, as_json: bool) -> None:
    """Show a plan."""
    from ai_video_editor.domain.plan import EditPlan
    from ai_video_editor.planning.service import plan_summary

    p = c.ws.repo.get(EditPlan, plan_id)
    if as_json:
        click.echo(p.model_dump_json(indent=2))
    else:
        click.echo(plan_summary(p))


@plan.command("list")
@click.argument("project_ref")
@pass_ctx
def plan_list(c: Context, project_ref: str) -> None:
    """List plans for a project."""
    from ai_video_editor.domain.plan import EditPlan

    for p in c.ws.repo.list(EditPlan, project_id=c.ws.project(project_ref).id):
        parent = f" (revision of {p.parent_plan_id})" if p.parent_plan_id else ""
        click.echo(f"{p.id}  {p.created_at:%Y-%m-%d %H:%M}  {p.planner.name}  "
                   f"{p.program_duration:.1f}s  clips={len(p.clips)}{parent}")


@plan.command("validate")
@click.argument("ref")
@pass_ctx
def plan_validate(c: Context, ref: str) -> None:
    """Validate a stored plan id or a plan JSON file."""
    from ai_video_editor.domain.plan import EditPlan
    from ai_video_editor.errors import PlanValidationError
    from ai_video_editor.planning.service import load_plan_file, plan_profile
    from ai_video_editor.planning.validation import validate_plan

    try:
        p = load_plan_file(Path(ref)) if Path(ref).is_file() else c.ws.repo.get(EditPlan, ref)
    except PlanValidationError as exc:  # unreadable or off-schema file: list each problem
        click.echo(f"error: {exc}" if not exc.errors else f"invalid plan file {ref}")
        for e in exc.errors:
            click.echo(f"error: {e}")
        click.echo("invalid")
        raise SystemExit(1) from exc
    report = validate_plan(c.ws, p, profile=plan_profile(c.ws, p))
    for e in report.errors:
        click.echo(f"error: {e}")
    for w in report.warnings:
        click.echo(f"warning: {w}")
    click.echo("valid" if report.ok else "invalid")
    if not report.ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------- render


@cli.command()
@click.argument("plan_id")
@click.option("--quality", type=click.Choice(["draft", "final"]), default="draft")
@click.option("--output", type=click.Path(path_type=Path))
@pass_ctx
def render(c: Context, plan_id: str, quality: str, output: Path | None) -> None:
    """Render a plan with FFmpeg and write a QA report next to it."""
    from ai_video_editor.domain.common import new_id
    from ai_video_editor.domain.plan import EditPlan
    from ai_video_editor.rendering.ffmpeg_renderer import Renderer
    from ai_video_editor.rendering.qa import run_qa, write_qa
    from ai_video_editor.storage.records import RenderRecord

    p = c.ws.repo.get(EditPlan, plan_id)
    record = RenderRecord(id=new_id("render"), edit_plan_id=p.id, output_path="",
                          quality=quality)
    try:
        result = Renderer(c.ws).render(p, quality=quality, output=output)  # type: ignore[arg-type]
    except EditorError as exc:
        record.error = str(exc)
        c.ws.repo.save(record)
        raise
    report = run_qa(c.ws, p, result.output, result.settings)
    qa_json, qa_md = write_qa(report, result.output)
    record.output_path = str(result.output)
    record.succeeded = report.status != "fail"
    record.qa_report_path = str(qa_json)
    record.settings = {"width": result.settings.width, "height": result.settings.height,
                       "fps": result.settings.fps, "crf": result.settings.crf,
                       "preset": result.settings.preset}
    c.ws.repo.save(record)
    click.echo(f"rendered {result.output} ({result.intermediates_rendered} clips rendered, "
               f"{result.intermediates_reused} reused)")
    if result.srt:
        click.echo(f"captions: {result.srt}")
    click.echo(f"QA {report.status.upper()}: {qa_md}")
    for check in report.checks:
        if check.status != "pass":
            click.echo(f"  {check.status}: {check.name}: {check.detail}")


def _register_extensions() -> None:
    """Attach the command modules that live outside this file.

    They import Context/pass_ctx/echo_json from here, so they are imported only after
    everything above is defined. Each register() adds to existing groups ('plan',
    'profile') rather than replacing them.
    """
    from ai_video_editor import cli_eval, cli_export, cli_feedback

    for module in (cli_feedback, cli_eval, cli_export):
        module.register(cli)


_register_extensions()


def error_lines(exc: EditorError) -> list[str]:
    """The message for a failed command, plus each validation error not already in it."""
    text = str(exc)
    details = [e for e in getattr(exc, "errors", None) or [] if e not in text]
    return [f"error: {text}", *(f"  - {e}" for e in details)]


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
        for line in error_lines(exc):
            click.echo(line, err=True)
        sys.exit(2)
    except SystemExit:
        raise


if __name__ == "__main__":
    main()
