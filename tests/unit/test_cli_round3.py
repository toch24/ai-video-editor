"""CLI wiring for round-3 features: the max-pause preference and validation error detail."""

from __future__ import annotations

from click.testing import CliRunner

from ai_video_editor.cli import cli, error_lines
from ai_video_editor.errors import EditorError, PlanValidationError
from ai_video_editor.style.profile_builder import build_profile, latest_profile
from tests.builders import Builder
from tests.unit.test_profile import montage_projects


def test_profile_prefs_sets_the_max_kept_pause(ws) -> None:
    montage_projects(Builder(ws.repo), n=1)
    build_profile(ws, "me", scope_tags=["travel"])
    base = ["--data-dir", str(ws.settings.data_dir), "--outputs-dir",
            str(ws.settings.outputs_dir), "profile", "prefs", "me"]
    result = CliRunner().invoke(cli, [*base, "--max-pause", "1.2"])
    assert result.exit_code == 0, result.output
    prof = latest_profile(ws, "me")
    assert prof is not None and prof.explicit_preferences.max_pause_seconds == 1.2
    bad = CliRunner().invoke(cli, [*base, "--max-pause", "0"])
    assert bad.exit_code != 0
    prof = latest_profile(ws, "me")
    assert prof is not None and prof.explicit_preferences.max_pause_seconds == 1.2


def test_validation_errors_are_listed_under_the_message() -> None:
    exc = PlanValidationError("the generated plan failed validation",
                              ["program is 14.53s, target 14.0s", "clip c3: gap"])
    assert error_lines(exc) == ["error: the generated plan failed validation",
                                "  - program is 14.53s, target 14.0s", "  - clip c3: gap"]
    # Errors already spelled out in the message are not repeated.
    inline = PlanValidationError("plan p is invalid: clip c3: gap", ["clip c3: gap"])
    assert error_lines(inline) == ["error: plan p is invalid: clip c3: gap"]
    assert error_lines(EditorError("boom")) == ["error: boom"]
