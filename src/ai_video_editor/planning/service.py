"""Entry point used by the CLI: build context, plan, validate, persist."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from ai_video_editor.domain.plan import EditPlan
from ai_video_editor.domain.profile import CreatorProfile
from ai_video_editor.errors import PlanValidationError
from ai_video_editor.planning.baseline import plan_baseline
from ai_video_editor.planning.context import PlanningContext
from ai_video_editor.planning.llm import LLMPlanner
from ai_video_editor.planning.providers import LLMProvider, get_provider
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.validation import ValidationReport, validate_plan
from ai_video_editor.workspace import Workspace

PlannerChoice = Literal["auto", "baseline", "llm"]


@dataclass
class PlanResult:
    plan: EditPlan
    validation: ValidationReport
    json_path: Path


def make_plan(
    ws: Workspace,
    request: PlanRequest,
    *,
    planner: PlannerChoice = "auto",
    provider: LLMProvider | None = None,
    persist: bool = True,
) -> PlanResult:
    ctx = PlanningContext.build(ws, request)
    if planner != "baseline" and provider is None:
        provider = get_provider(ws.settings)
    if planner == "llm" and provider is None:
        raise PlanValidationError("no LLM provider configured (set AVE_LLM_PROVIDER)")
    plan = LLMPlanner(provider).plan(ctx) if provider is not None and planner != "baseline" \
        else plan_baseline(ctx)
    report = validate_plan(ws, plan, profile=ctx.profile)
    if not report.ok:
        raise PlanValidationError("the generated plan failed validation", report.errors)
    plan.warnings += [w for w in report.warnings if w not in plan.warnings]
    path = save_plan(ws, plan) if persist else Path()
    return PlanResult(plan, report, path)


def save_plan(ws: Workspace, plan: EditPlan) -> Path:
    ws.repo.save(plan)
    return write_plan_json(ws, plan)


def write_plan_json(ws: Workspace, plan: EditPlan) -> Path:
    path = ws.output_path("plans", f"{plan.id}.json")
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_plan_file(path: Path) -> EditPlan:
    """Load a hand-edited plan JSON (strict schema: unknown fields are rejected).

    A file that is not JSON or does not match the schema raises ``PlanValidationError``
    with one message per problem, so commands report it instead of a traceback.
    """
    try:
        return EditPlan.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PlanValidationError(f"invalid plan file {path}: not readable JSON ({exc})",
                                  [str(exc)]) from exc
    except ValidationError as exc:
        errors = [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
                  for e in exc.errors()]
        raise PlanValidationError(f"invalid plan file {path}: " + "; ".join(errors),
                                  errors) from exc


def plan_profile(ws: Workspace, plan: EditPlan) -> CreatorProfile | None:
    pid = plan.planner.profile_id
    return ws.repo.find(CreatorProfile, pid) if pid else None


def plan_summary(plan: EditPlan) -> str:
    lines = [
        f"plan {plan.id}  driver={plan.driver.value} ordering={plan.ordering.value}  "
        f"program {plan.program_duration:.2f}s (target {plan.target_duration_seconds:.2f}s "
        f"±{plan.duration_tolerance_seconds:.2f}s)  planner={plan.planner.name}",
    ]
    for clip in sorted(plan.clips, key=lambda c: (c.track.value, c.timeline_start_seconds)):
        trans = "" if clip.transition_in.type == "cut" else \
            f" [{clip.transition_in.type} {clip.transition_in.duration_seconds:.2f}s]"
        lines.append(
            f"  {clip.id} {clip.track.value} {clip.timeline_start_seconds:7.2f}-"
            f"{clip.timeline_end_seconds:7.2f}  src {clip.source_start_seconds:7.2f}-"
            f"{clip.source_end_seconds:7.2f}{trans}  {clip.rationale or ''}"[:220]
        )
    lines += [f"  warning: {w}" for w in plan.warnings]
    return "\n".join(lines)
