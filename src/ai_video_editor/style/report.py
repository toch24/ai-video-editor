"""Human-readable profile report (Markdown)."""

from __future__ import annotations

from ai_video_editor.domain.profile import CreatorProfile, DistStat, Stat


def _stat(label: str, stat: Stat | None, fmt: str = "{:.2f}") -> str | None:
    if stat is None:
        return None
    ci = ""
    if stat.ci_low is not None and stat.ci_high is not None:
        ci = f" (90% CI {fmt.format(stat.ci_low)}–{fmt.format(stat.ci_high)})"
    note = f" — {stat.note}" if stat.note else ""
    return (f"| {label} | {fmt.format(stat.value)}{ci} | n={stat.n}, timelines={stat.sources} "
            f"| {stat.provenance.value} | {stat.confidence.value} |{note}")


def _dist(label: str, stat: DistStat | None, unit: str = "s") -> str | None:
    if stat is None:
        return None
    d = stat.distribution
    return (f"| {label} | median {d.median:.2f}{unit} (p10 {d.p10:.2f}, p90 {d.p90:.2f}) "
            f"| n={d.n}, timelines={stat.sources} | {stat.provenance.value} "
            f"| {stat.confidence.value} |")


def _name(value: object) -> str:
    return str(getattr(value, "value", value)) if value is not None else "unknown"


def profile_report(profile: CreatorProfile) -> str:
    s = profile.statistics
    lines = [
        f"# Creator profile: {profile.name} (v{profile.version})",
        "",
        f"- Scope tags: {', '.join(profile.scope_tags) or 'all content'}",
        f"- Editor timelines analysed: {s.timelines_analyzed}; rendered-only references: "
        f"{s.rendered_references_analyzed}",
        f"- Inferred edit driver: **{_name(s.inferred_driver)}**"
        f" ({s.driver_evidence or 'no evidence'})",
        f"- Inferred ordering: **{_name(s.inferred_ordering)}**"
        f" ({s.ordering_evidence or 'no evidence'})",
        "",
    ]
    if profile.warnings:
        lines += ["## Data sufficiency", ""] + [f"- {w}" for w in profile.warnings] + [""]

    rows = [
        _dist("Program duration", s.program_duration),
        _dist("Shot duration (V1)", s.shot_duration),
        *[_dist(f"Shot duration – {k}", v) for k, v in s.shot_duration_by_section.items()],
        _dist("Overlay/cutaway duration", s.overlay_duration),
        _stat("Overlay coverage of program", s.overlay_coverage),
        _stat("Overlays per minute", s.overlays_per_minute),
        _stat("Speech coverage of program", s.speech_coverage),
        _stat("Speech in intro", s.intro_speech_ratio),
        _dist("Lead-in before speech", s.speech_padding_pre),
        _dist("Tail after speech", s.speech_padding_post),
        _dist("Pauses kept inside speech", s.kept_pause),
        _dist("Pauses cut out (jump cut)", s.removed_pause),
        _stat("Longest kept pause", s.max_kept_pause, "{:.2f}s"),
        _stat("Music bed present", s.music_presence),
        _dist("Beats per shot", s.beats_per_shot, unit=" beats"),
        _stat("Chronological ordering (tau)", s.chronology),
        _stat("Jump-cut rate", s.jump_cut_rate),
        _stat("Jump cuts covered by cutaways", s.jump_cut_cover_rate),
        _stat("Speed-change rate", s.speed_change_rate),
        _stat("Starts with fade-in", s.starts_with_fade_in),
        _stat("Ends with fade-out", s.ends_with_fade_out),
        _stat("Share of footage used", s.source_selectivity),
        *[_stat(f"Transition: {k}", v) for k, v in sorted(s.transition_rates.items())],
    ]
    lines += ["## Measured statistics", "",
              "| Statistic | Value | Samples | Provenance | Confidence |",
              "| --- | --- | --- | --- | --- |"]
    lines += [r for r in rows if r]
    if s.beat_alignment:
        b = s.beat_alignment
        lines += ["", f"Cut/beat alignment: {b.aligned_fraction:.0%} of {b.n_cuts} cuts within "
                      f"±{b.tolerance_seconds * 1000:.0f} ms of a beat vs {b.chance_fraction:.0%} "
                      f"by chance (lift {b.lift:.2f}; {b.provenance.value}, "
                      f"{b.confidence.value} confidence)."]
    if s.pacing_curve:
        lines += ["", "Pacing curve (median shot length by position): " + ", ".join(
            f"{p.position_start:.0%}–{p.position_end:.0%}: {p.median_shot_seconds:.2f}s (n={p.n})"
            for p in s.pacing_curve)]
    if s.effects_seen:
        lines += ["", "Effects seen (recorded, not rendered): " + ", ".join(
            f"{k} ×{v}" for k, v in sorted(s.effects_seen.items()))]
    prefs = profile.explicit_preferences.model_dump(exclude_none=True, exclude_defaults=True)
    lines += ["", "## Explicit preferences", ""]
    lines += [f"- {k}: {v}" for k, v in prefs.items()] or ["- none set"]
    adj = profile.adjustments
    if adj.events_used:
        lines += ["", "## Adjustments from corrections", "",
                  f"- based on {adj.events_used} feedback events"]
        if adj.duration_scale:
            lines.append(f"- shot duration scale: ×{adj.duration_scale.value:.2f} "
                         f"(n={adj.duration_scale.n}, {adj.duration_scale.confidence.value})")
        for k, v in adj.transition_bias.items():
            lines.append(f"- transition '{k}' rate shift: {v.value:+.2f} (n={v.n})")
        lines += [f"- {n}" for n in adj.notes]
    return "\n".join(lines) + "\n"
