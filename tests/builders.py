"""Build catalog records directly (no media) for fast, exact unit tests."""

from __future__ import annotations

import hashlib
import itertools
from datetime import UTC, datetime, timedelta

from ai_video_editor.domain.common import Provenance, StageResult, StageStatus, new_id
from ai_video_editor.domain.models import (
    AudioFeatures,
    EditDecision,
    ImportStatus,
    MediaAsset,
    MediaRole,
    Project,
    QualitySignals,
    ReferenceTimeline,
    Shot,
    TrackKind,
    Transcript,
    TranscriptSegment,
    Transition,
    TransitionType,
)

T0 = datetime(2024, 1, 1, tzinfo=UTC)


class Builder:
    def __init__(self, repo):
        self.repo = repo

    def project(self, name: str = "p", tags: list[str] | None = None, *,
                footage_complete: bool = False) -> Project:
        proj = Project(id=new_id("proj"), name=name, content_tags=tags or [],
                       media_roots=["/media"], footage_complete=footage_complete)
        self.repo.save(proj)
        return proj

    def asset(self, project: Project, filename: str, duration: float, *,
              role: MediaRole = MediaRole.FOOTAGE, minutes: float = 0.0,
              has_video: bool | None = None, has_audio: bool = True,
              transcript: list[tuple[float, float, str]] | None = None,
              beats: list[float] | None = None) -> MediaAsset:
        video = has_video if has_video is not None else role != MediaRole.MUSIC
        asset = MediaAsset(
            id=new_id("asset"), project_id=project.id, role=role, path=f"/media/{filename}",
            filename=filename, size_bytes=1000, mtime=0.0, duration_seconds=duration,
            has_video=video, has_audio=has_audio, width=1920 if video else None,
            height=1080 if video else None, fps=25.0 if video else None,
            creation_time=T0 + timedelta(minutes=minutes), content_hash=new_id("h"),
            analysis={"probe": StageResult(status=StageStatus.COMPLETE)},
        )
        if transcript is not None:
            asset.analysis["transcript"] = StageResult(status=StageStatus.COMPLETE,
                                                       method="sidecar")
            self.repo.save(Transcript(
                id=new_id("tr"), media_asset_id=asset.id, provider="test",
                segments=[TranscriptSegment(start=a, end=b, text=t) for a, b, t in transcript],
            ))
        if beats is not None:
            asset.analysis["audio"] = StageResult(status=StageStatus.COMPLETE)
            self.repo.save(AudioFeatures(
                id=new_id("aud"), media_asset_id=asset.id, method="test",
                duration_seconds=duration, hop_seconds=0.1, beat_times=beats,
                tempo_bpm=60.0 / (beats[1] - beats[0]) if len(beats) > 1 else None,
            ))
        self.repo.save(asset)
        return asset

    def shots(self, asset: MediaAsset, bounds: list[float], *, motion: float = 0.02,
              sharpness: float = 200.0, brightness: float = 0.5,
              speech_ratio: float | None = None, texts: list[str] | None = None) -> list[Shot]:
        shots = []
        for i, (a, b) in enumerate(itertools.pairwise(bounds)):
            shots.append(Shot(
                id=f"shot_{asset.id}_{i}", project_id=asset.project_id, media_asset_id=asset.id,
                index=i, source_start_seconds=a, source_end_seconds=b, detection_method="test",
                quality=QualitySignals(sharpness=sharpness, brightness=brightness,
                                       contrast=0.2, motion=motion, black_ratio=0.0),
                speech_ratio=speech_ratio,
                transcript_text=texts[i] if texts else None,
                dhash=hashlib.sha1(f"{asset.id}{i}".encode()).hexdigest()[:16],
            ))
        self.repo.save_many(shots)
        asset.analysis["segments"] = StageResult(status=StageStatus.COMPLETE)
        asset.analysis["visual"] = StageResult(status=StageStatus.COMPLETE)
        self.repo.save(asset)
        return shots

    def timeline(self, project: Project, clips: list[dict], *, name: str = "edit",
                 provenance: Provenance = Provenance.TIMELINE,
                 render_asset_id: str | None = None) -> ReferenceTimeline:
        """clips: dicts with asset, src (start), dur, and optional track, speed, trans,
        trans_dur, at (timeline start; default = sequential on V1), kind, conf."""
        tl = ReferenceTimeline(
            id=new_id("tl"), project_id=project.id, name=name, source_format="test",
            raw_import_path="/x", import_status=ImportStatus.COMPLETE, provenance=provenance,
            render_asset_id=render_asset_id, video_track_count=2, audio_track_count=1,
        )
        cursor = {}
        decisions = []
        for i, c in enumerate(clips):
            kind = c.get("kind", TrackKind.VIDEO)
            track = c.get("track", 1)
            speed = c.get("speed", 1.0)
            key = (kind, track)
            start = c.get("at", cursor.get(key, 0.0))
            dur = c["dur"]
            trans = None
            if c.get("trans"):
                trans = Transition(type=TransitionType(c["trans"]),
                                   duration_seconds=c.get("trans_dur", 0.5))
            asset = c.get("asset")
            decisions.append(EditDecision(
                id=new_id("ed"), reference_timeline_id=tl.id,
                media_asset_id=asset.id if asset else None,
                source_name=asset.filename if asset else "missing.mov",
                source_start_seconds=c["src"], source_end_seconds=c["src"] + dur * speed,
                timeline_start_seconds=start, timeline_end_seconds=start + dur,
                track_kind=kind, track_index=track, order_index=i, speed=speed,
                transition_in=trans, mapping_confidence=c.get("conf", 1.0 if asset else 0.0),
                mapping_method="test", provenance=provenance,
            ))
            cursor[key] = start + dur
        tl.duration_seconds = max(d.timeline_end_seconds for d in decisions)
        self.repo.save(tl)
        self.repo.save_many(decisions)
        return tl
