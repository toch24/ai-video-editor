"""Export an edit plan to an NLE through OpenTimelineIO.

Tracks: V1 (primary picture), V2 (cutaways), A1 (V1 source sound), A2 (music).
A plan crossfade (incoming clip overlaps the previous one by ``d``) becomes an OTIO
transition centred on a cut at the middle of the overlap, which is how NLEs model it.
EDL can carry only V1; other tracks are reported as dropped.
"""

from __future__ import annotations

from pathlib import Path

from ai_video_editor.domain.models import MediaAsset
from ai_video_editor.domain.plan import EditPlan, PlanClip, Track
from ai_video_editor.errors import EditorError
from ai_video_editor.timeline.importer import parse_timecode
from ai_video_editor.workspace import Workspace

EXPORT_FORMATS = {"otio": ("otio_json", ".otio"), "fcp_xml": ("fcp_xml", ".xml"),
                  "fcpx_xml": ("fcpx_xml", ".fcpxml"), "edl": ("cmx_3600", ".edl")}


def build_otio(ws: Workspace, plan: EditPlan, *, fps: float | None = None):
    import opentimelineio as otio
    from opentimelineio.opentime import RationalTime, TimeRange

    rate = fps or plan.output.fps
    assets = {a.id: a for a in ws.repo.list(
        MediaAsset, id=sorted({c.media_asset_id for c in plan.clips}))}

    def rt(seconds: float) -> RationalTime:
        return RationalTime(round(seconds * rate), rate)

    def media_ref(asset: MediaAsset):
        offset = parse_timecode(asset.start_timecode, asset.fps) or 0.0
        return otio.schema.ExternalReference(
            target_url=Path(asset.path).as_uri(),
            available_range=TimeRange(rt(offset), rt(asset.duration_seconds or 0.0)),
        ), offset

    def make_clip(c: PlanClip, src_start: float, src_end: float):
        asset = assets[c.media_asset_id]
        ref, offset = media_ref(asset)
        duration = (src_end - src_start) / c.speed
        clip = otio.schema.Clip(name=asset.filename, media_reference=ref,
                                source_range=TimeRange(rt(offset + src_start), rt(duration)))
        if abs(c.speed - 1.0) > 1e-6:
            clip.effects.append(otio.schema.LinearTimeWarp(time_scalar=c.speed))
        clip.metadata["ai_video_editor"] = {"clip_id": c.id, "plan_id": plan.id,
                                            "rationale": c.rationale or ""}
        return clip

    timeline = otio.schema.Timeline(name=f"{plan.id} draft")
    v1 = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    a1 = otio.schema.Track(name="A1", kind=otio.schema.TrackKind.Audio)
    primary = plan.track_clips(Track.V1)
    trims: list[tuple[float, float]] = [(c.source_start_seconds, c.source_end_seconds)
                                        for c in primary]
    for i, clip in enumerate(primary):
        if i and clip.transition_in.type == "crossfade":
            half = clip.transition_in.duration_seconds / 2
            ps, pe = trims[i - 1]
            trims[i - 1] = (ps, pe - half * primary[i - 1].speed)
            s, e = trims[i]
            trims[i] = (s + half * clip.speed, e)
    for i, clip in enumerate(primary):
        trans = clip.transition_in
        if i and trans.type != "cut":
            half = rt(trans.duration_seconds / 2)
            name = "Cross Dissolve" if trans.type == "crossfade" else "Dip to Black"
            v1.append(otio.schema.Transition(
                name=name, transition_type=otio.schema.TransitionTypes.SMPTE_Dissolve,
                in_offset=half, out_offset=half))
        v1.append(make_clip(clip, *trims[i]))
        if clip.use_source_audio and assets[clip.media_asset_id].has_audio:
            a1.append(make_clip(clip, *trims[i]))
        else:
            a1.append(otio.schema.Gap(source_range=TimeRange(
                rt(0), rt((trims[i][1] - trims[i][0]) / clip.speed))))
    timeline.tracks.append(v1)

    def placed_track(name: str, kind: str, clips: list[PlanClip]):
        track = otio.schema.Track(name=name, kind=kind)
        cursor = 0.0
        for c in clips:
            if c.timeline_start_seconds > cursor + 1e-6:
                track.append(otio.schema.Gap(source_range=TimeRange(
                    rt(0), rt(c.timeline_start_seconds) - rt(cursor))))
            track.append(make_clip(c, c.source_start_seconds, c.source_end_seconds))
            cursor = c.timeline_end_seconds
        return track

    overlays = plan.track_clips(Track.V2)
    if overlays:
        timeline.tracks.append(placed_track("V2", otio.schema.TrackKind.Video, overlays))
    timeline.tracks.append(a1)
    music = plan.track_clips(Track.M1)
    if music:
        timeline.tracks.append(placed_track("A2", otio.schema.TrackKind.Audio, music))
    return timeline


def export_plan(ws: Workspace, plan: EditPlan, fmt: str, output: Path | None = None
                ) -> tuple[Path, list[str]]:
    import opentimelineio as otio

    if fmt not in EXPORT_FORMATS:
        raise EditorError(f"unknown export format '{fmt}'; use one of {sorted(EXPORT_FORMATS)}")
    adapter, suffix = EXPORT_FORMATS[fmt]
    timeline = build_otio(ws, plan)
    warnings: list[str] = []
    if fmt == "edl":
        dropped = [t.name for t in timeline.tracks if t.name != "V1"]
        timeline.tracks[:] = [t for t in timeline.tracks if t.name == "V1"]
        if dropped:
            warnings.append(f"EDL holds one video track; dropped {', '.join(dropped)}")
    path = output or ws.output_path("exports", f"{plan.id}{suffix}")
    path = ws.ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(timeline, str(path), adapter_name=adapter)
    return path, warnings
