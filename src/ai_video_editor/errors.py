"""Exception types shared across modules."""


class EditorError(Exception):
    """Base class for expected, user-facing errors."""


class ToolMissingError(EditorError):
    """A required external tool (ffmpeg, ffprobe) or optional package is unavailable."""


class MediaError(EditorError):
    """A media file could not be read, probed or decoded."""


class PathNotAllowedError(EditorError):
    """A path falls outside the configured project/media roots."""


class NotFoundError(EditorError):
    """A requested record does not exist in the catalog."""


class TimelineImportError(EditorError):
    """A reference timeline could not be imported."""


class PlanValidationError(EditorError):
    """An edit plan failed validation and cannot be rendered."""

    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or []


class ProviderError(EditorError):
    """An optional model provider (LLM, vision, transcription) failed or is not configured."""


class RenderError(EditorError):
    """FFmpeg rendering failed."""
