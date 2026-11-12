"""Analysis orchestration: independently runnable, cached, resumable stages.

Each stage records a ``StageResult`` (status, method, model, parameter hash, error) on the
asset and is persisted immediately, so an interrupted run resumes where it stopped.
A stage is skipped when it already completed with the same parameters. Failures are
recorded per asset and stage; they never abort the rest of the run.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ai_video_editor.analysis import audio as audio_mod
from ai_video_editor.analysis.audio import analyze_audio
from ai_video_editor.analysis.segmentation import segment_media
from ai_video_editor.analysis.transcription import Transcriber, build_transcribers, find_sidecar
from ai_video_editor.analysis.visual import analyze_visual
from ai_video_editor.domain.common import StageResult, StageStatus, utcnow
from ai_video_editor.domain.models import (
    AssetStatus,
    AudioFeatures,
    MediaAsset,
    MediaRole,
    Project,
    Shot,
    Transcript,
)
from ai_video_editor.errors import PathNotAllowedError, ProviderError, ToolMissingError
from ai_video_editor.ingest.inventory import display_dimensions
from ai_video_editor.tools import has_package
from ai_video_editor.workspace import Workspace

STAGES = ("segments", "visual", "transcript", "audio")

ProgressFn = Callable[[str], None]


def stages_for(asset: MediaAsset) -> list[str]:
    stages: list[str] = []
    if asset.role == MediaRole.MUSIC:
        return ["audio"] if asset.has_audio else []
    if asset.has_video:
        stages.append("segments")
        if asset.role == MediaRole.FOOTAGE:
            stages.append("visual")
    if asset.has_audio:
        if asset.role in (MediaRole.FOOTAGE, MediaRole.REFERENCE_RENDER, MediaRole.OTHER):
            stages.append("transcript")
        stages.append("audio")
    return stages


def params_hash(stage: str, ws: Workspace, asset: MediaAsset) -> str:
    s = ws.settings
    params: dict[str, object] = {"stage": stage, "hash": asset.content_hash}
    probe = asset.analysis.get("probe")
    facts = probe.detail if probe is not None else {}
    if stage == "segments":
        params |= {
            "segmenter": s.segmenter, "threshold": s.scene_threshold,
            "min": s.min_shot_seconds, "max": s.max_segment_seconds,
            "split": asset.role != MediaRole.REFERENCE_RENDER,
        }
        if facts.get("interlaced"):
            # Before the stuck-decode guard, interlaced files could get no cuts at all.
            params["decode_guard"] = 1
    elif stage == "visual":
        params |= {"fps": s.visual_sample_fps, "width": s.frame_width, "n": s.frames_per_shot,
                   "segments": (asset.analysis.get("segments") or StageResult(
                       status=StageStatus.PENDING)).params_hash}
        if display_dimensions(asset) != asset.display_size:
            # Anamorphic: frames are sampled at the display aspect.
            params["display"] = list(display_dimensions(asset) or ())
    elif stage == "transcript":
        params |= {"transcriber": s.transcriber, "model": s.whisper_model,
                   "sidecar": _sidecar_fingerprint(ws, asset)}
    elif stage == "audio":
        beats = asset.role in (MediaRole.MUSIC, MediaRole.REFERENCE_RENDER)
        params |= {"beats": beats, "loudness": audio_mod.LOUDNESS_METHOD}
        if beats:
            # A new tracker version, or installing/removing librosa, re-runs the stage.
            params |= {"tracker": audio_mod.BEAT_METHOD,
                       "librosa": has_package("librosa")}
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def _sidecar_fingerprint(ws: Workspace, asset: MediaAsset) -> list[object] | None:
    """Identity of the subtitle sidecar next to the media, so edits invalidate the transcript."""
    try:
        sidecar = find_sidecar(ws.asset_file(asset))
        if sidecar is None:
            return None
        stat = sidecar.stat()
    except (OSError, PathNotAllowedError):
        return None
    return [sidecar.name, stat.st_size, stat.st_mtime_ns]


@dataclass
class AnalysisReport:
    results: dict[str, dict[str, str]] = field(default_factory=dict)  # asset -> stage -> status
    errors: dict[str, dict[str, str]] = field(default_factory=dict)

    def record(self, asset: MediaAsset, stage: str, result: StageResult) -> None:
        self.results.setdefault(asset.filename, {})[stage] = result.status.value
        if result.error:
            self.errors.setdefault(asset.filename, {})[stage] = result.error

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for stages in self.results.values():
            for status in stages.values():
                out[status] = out.get(status, 0) + 1
        return out


def shot_id(asset_id: str, index: int) -> str:
    return f"shot_{asset_id.removeprefix('asset_')}_{index:04d}"


class AnalysisPipeline:
    def __init__(self, ws: Workspace, *, progress: ProgressFn | None = None):
        self.ws = ws
        self.progress = progress or (lambda _msg: None)
        self._transcribers: list[Transcriber] | None = None
        self._transcriber_error: str | None = None

    # ------------------------------------------------------------------ public

    def analyze_project(
        self,
        project: Project,
        *,
        stages: list[str] | None = None,
        force: bool = False,
        asset_ids: list[str] | None = None,
    ) -> AnalysisReport:
        self.ws.ffmpeg.require()
        report = AnalysisReport()
        wanted = list(stages or STAGES)
        for asset in self.ws.repo.list(MediaAsset, project_id=project.id):
            if asset_ids and asset.id not in asset_ids:
                continue
            if asset.status != AssetStatus.OK or asset.duration_seconds is None:
                continue
            self.analyze_asset(asset, wanted, force=force, report=report)
        return report

    def analyze_asset(
        self, asset: MediaAsset, stages: list[str], *, force: bool, report: AnalysisReport
    ) -> None:
        try:
            path = self.ws.asset_file(asset)
        except PathNotAllowedError as exc:
            # e.g. a symlink retargeted outside the roots: refuse this asset, keep going.
            asset.status = AssetStatus.UNREADABLE
            asset.error_details = str(exc)
            self.ws.repo.save(asset)
            report.errors.setdefault(asset.filename, {})["path"] = str(exc)
            return
        if not path.exists():
            asset.status = AssetStatus.MISSING
            asset.error_details = "file no longer exists"
            self.ws.repo.save(asset)
            return
        changed_speech_inputs = False
        for stage in [s for s in stages_for(asset) if s in stages]:
            phash = params_hash(stage, self.ws, asset)
            previous = asset.analysis.get(stage)
            if (
                not force
                and previous is not None
                and previous.status == StageStatus.COMPLETE
                and previous.params_hash == phash
            ):
                report.record(asset, stage, previous)
                continue
            self.progress(f"{asset.filename}: {stage}")
            try:
                result = getattr(self, f"_stage_{stage}")(asset, path)
            except ToolMissingError:
                raise
            except ProviderError as exc:
                result = StageResult(status=StageStatus.UNAVAILABLE, error=str(exc))
            except Exception as exc:  # recorded, never aborts the run
                result = StageResult(
                    status=StageStatus.FAILED, error=f"{type(exc).__name__}: {exc}"
                )
            result.params_hash = phash if result.status == StageStatus.COMPLETE else None
            result.updated_at = utcnow()
            asset.analysis[stage] = result
            asset.updated_at = utcnow()
            self.ws.repo.save(asset)
            report.record(asset, stage, result)
            if stage in ("segments", "transcript") and result.status == StageStatus.COMPLETE:
                changed_speech_inputs = True
        if changed_speech_inputs:
            link_speech_to_shots(self.ws, asset)

    # ------------------------------------------------------------------ stages

    def _stage_segments(self, asset: MediaAsset, path: Path) -> StageResult:
        assert asset.duration_seconds is not None
        segments, method = segment_media(
            self.ws.ffmpeg, path, asset.duration_seconds, self.ws.settings,
            split_long=asset.role != MediaRole.REFERENCE_RENDER,
        )
        shots = [
            Shot(
                id=shot_id(asset.id, i),
                project_id=asset.project_id,
                media_asset_id=asset.id,
                index=i,
                source_start_seconds=round(seg.start, 4),
                source_end_seconds=round(seg.end, 4),
                detection_method=method,
            )
            for i, seg in enumerate(segments)
        ]
        with self.ws.repo.transaction():
            self.ws.repo.delete_where(Shot, media_asset_id=asset.id)
            self.ws.repo.save_many(shots)
        # Downstream per-shot results no longer match the new segmentation.
        asset.analysis.pop("visual", None)
        return StageResult(
            status=StageStatus.COMPLETE, method=method, detail={"shots": len(shots)}
        )

    def _stage_visual(self, asset: MediaAsset, path: Path) -> StageResult:
        shots = sorted(self.ws.repo.list(Shot, media_asset_id=asset.id), key=lambda s: s.index)
        if not shots:
            return StageResult(status=StageStatus.SKIPPED, error="no shots; run segments first")
        frames_dir = self.ws.cache_path("frames", asset.id, "x").parent
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        analyze_visual(
            self.ws.ffmpeg, path, asset, shots, self.ws.settings,
            frames_dir=frames_dir,
            samples_path=self.ws.cache_path("visual", f"{asset.id}.npz"),
            embeddings_path=self.ws.cache_path("embeddings", f"{asset.id}.npy"),
        )
        self.ws.repo.save_many(shots)
        return StageResult(
            status=StageStatus.COMPLETE, method="luma-v1+visual-hist-v1",
            detail={"shots": len(shots), "sample_fps": self.ws.settings.visual_sample_fps},
        )

    def _get_transcribers(self) -> list[Transcriber]:
        if self._transcribers is None:
            try:
                self._transcribers = build_transcribers(self.ws.settings)
            except ProviderError as exc:
                self._transcribers, self._transcriber_error = [], str(exc)
        return self._transcribers

    def _stage_transcript(self, asset: MediaAsset, path: Path) -> StageResult:
        transcribers = self._get_transcribers()
        if not transcribers:
            raise ProviderError(self._transcriber_error or "transcription disabled")
        for transcriber in transcribers:
            transcript = transcriber.transcribe(path, asset)
            if transcript is None:
                continue
            with self.ws.repo.transaction():
                self.ws.repo.delete_where(Transcript, media_asset_id=asset.id)
                self.ws.repo.save(transcript)
            return StageResult(
                status=StageStatus.COMPLETE, method=transcriber.name,
                model=transcript.model, detail={"segments": len(transcript.segments)},
            )
        names = ", ".join(t.name for t in transcribers)
        raise ProviderError(
            f"no transcript produced by [{names}]; add a .srt/.vtt sidecar or install the "
            "'transcribe' extra"
        )

    def _stage_audio(self, asset: MediaAsset, path: Path) -> StageResult:
        with_beats = asset.role in (MediaRole.MUSIC, MediaRole.REFERENCE_RENDER)
        features = analyze_audio(
            self.ws.ffmpeg, path, asset, with_beats=with_beats,
            curve_path=self.ws.cache_path("audio", f"{asset.id}.npy"),
        )
        with self.ws.repo.transaction():
            self.ws.repo.delete_where(AudioFeatures, media_asset_id=asset.id)
            self.ws.repo.save(features)
        return StageResult(
            status=StageStatus.COMPLETE, method=features.method,
            detail={"beats": len(features.beat_times), "tempo_bpm": features.tempo_bpm},
        )


def link_speech_to_shots(ws: Workspace, asset: MediaAsset) -> None:
    """Attach transcript text and speech coverage to each shot of ``asset``."""
    shots = ws.repo.list(Shot, media_asset_id=asset.id)
    if not shots:
        return
    transcripts = ws.repo.list(Transcript, media_asset_id=asset.id)
    transcript = transcripts[-1] if transcripts else None
    for shot in shots:
        if transcript is None:
            shot.transcript_text, shot.speech_ratio = None, None
            continue
        dur = max(shot.duration_seconds, 1e-6)
        shot.speech_ratio = round(
            min(1.0, transcript.speech_seconds_between(
                shot.source_start_seconds, shot.source_end_seconds) / dur), 4
        )
        shot.transcript_text = transcript.text_between(
            shot.source_start_seconds, shot.source_end_seconds
        ) or None
    ws.repo.save_many(shots)
