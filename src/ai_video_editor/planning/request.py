"""What the user asks the planner for."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ai_video_editor.domain.profile import EditDriver, Ordering


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    project_id: str
    profile_id: str | None = None
    target_duration_seconds: float | None = Field(default=None, gt=0)
    duration_tolerance_seconds: float | None = Field(default=None, ge=0)
    strict_duration: bool = True
    aspect_ratio: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    fit: str | None = None
    instructions: str | None = None
    music_asset_ids: list[str] = Field(default_factory=list)
    # False means "no music at all"; an empty music_asset_ids alone means "pick from the
    # project's music assets".
    use_music: bool = True
    driver: EditDriver | None = None
    ordering: Ordering | None = None
    script_path: str | None = None
    captions: bool | None = None
    burn_in_captions: bool | None = None
    include_asset_ids: list[str] = Field(default_factory=list)
    exclude_asset_ids: list[str] = Field(default_factory=list)
    seed: int = 0
    max_llm_candidates: int = Field(default=60, ge=5, le=400)
    # Ablation switches used by the evaluation harness.
    use_profile: bool = True
    use_examples: bool = True
    use_feedback: bool = True
    # Feedback recorded on plans of these projects is ignored (rejection penalty and
    # feedback examples), so a held-out evaluation project cannot leak its own corrections.
    feedback_exclude_project_ids: list[str] = Field(default_factory=list)
