"""Cross-module behaviour added when the feedback, evaluation and export work was wired in."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from ai_video_editor.cli import cli
from ai_video_editor.domain.plan import Track
from ai_video_editor.errors import EditorError
from ai_video_editor.planning.context import pick_profile
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.style.profile_builder import build_profile
from tests.builders import Builder
from tests.unit.test_planning import new_travel_footage
from tests.unit.test_profile import montage_projects


def test_every_command_module_is_registered_once_on_the_shared_groups() -> None:
    names = set(cli.commands)
    assert {"plan", "profile", "feedback", "eval", "export"} <= names
    plan = cli.commands["plan"]
    profile = cli.commands["profile"]
    # Extension commands join the groups defined in cli.py instead of replacing them.
    assert {"create", "show", "list", "validate", "edit", "diff"} <= set(plan.commands)  # type: ignore[attr-defined]
    assert {"build", "show", "list", "prefs", "learn"} <= set(profile.commands)  # type: ignore[attr-defined]
    for group in ("plan", "feedback", "eval", "export", "profile"):
        result = CliRunner().invoke(cli, [group, "--help"])
        assert result.exit_code == 0, result.output


def test_eval_profiles_are_never_picked_for_everyday_planning(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b)
    mine = build_profile(ws, "me", scope_tags=["travel"])
    # Built later and scoped the same way, so it would win on recency.
    build_profile(ws, "eval:run1:tl_x", scope_tags=["travel"])
    proj, _, _ = new_travel_footage(b)
    picked = pick_profile(ws, proj)
    assert picked is not None and picked.id == mine.id


def test_profile_list_hides_eval_profiles_unless_asked(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b, n=1)
    build_profile(ws, "me", scope_tags=["travel"])
    build_profile(ws, "eval:run1:tl_x", scope_tags=["travel"])
    args = ["--data-dir", str(ws.settings.data_dir), "--outputs-dir",
            str(ws.settings.outputs_dir),
            "profile", "list"]
    shown = CliRunner().invoke(cli, args)
    assert shown.exit_code == 0, shown.output
    assert " me v1" in shown.output and "eval:run1" not in shown.output
    assert "1 evaluation profile(s) hidden" in shown.output
    everything = CliRunner().invoke(cli, [*args, "--all"])
    assert "eval:run1:tl_x" in everything.output


def test_use_music_false_plans_without_the_projects_music(ws) -> None:
    b = Builder(ws.repo)
    proj, _, song = new_travel_footage(b)
    with_music = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=12.0,
                                           use_profile=False), persist=False).plan
    assert with_music.track_clips(Track.M1)  # empty list = pick up project music
    silent = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=12.0,
                                       use_profile=False, use_music=False), persist=False)
    assert silent.validation.ok
    assert silent.plan.track_clips(Track.M1) == []
    assert "no music requested" in silent.plan.notes
    with pytest.raises(EditorError, match="music is turned off"):
        make_plan(ws, PlanRequest(project_id=proj.id, use_profile=False, use_music=False,
                                  music_asset_ids=[song.id]), persist=False)
