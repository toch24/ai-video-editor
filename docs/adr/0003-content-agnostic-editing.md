# ADR 0003: One content-agnostic editing model instead of per-genre pipelines

Status: accepted (Milestone 0)

## Context

The original plan targeted short travel montages first. The product must handle travel
videos, vlogs and movies (and anything else) without separate pipelines.

## Decision

Model the axes that actually change how footage is cut, and measure them per creator:

- **Edit driver** (`speech`, `music`, `visual`, `mixed`): inferred from reference
  timelines (speech coverage of V1, music presence, cut-to-beat lift over chance) and
  from new footage (speech coverage). Explicit preference overrides.
- **Ordering** (`chronological`, `source`, `script`, `free`): inferred from rank
  correlation of timeline order vs. capture time.
- **Structure**: shot-duration distributions per section, pacing curve, overlay/cutaway
  rate, jump-cut rate, transition and speed-change rates, speech padding.
- **Scale**: candidate sets are bounded per section, so long-form footage is planned in
  sections rather than in one prompt.

Content type is a free-form project tag used only to *scope* profiles (a creator's vlog
profile vs. their travel profile). No code branches on a tag value.

## Consequences

- The same planner produces a beat-cut 30 s montage, a speech-driven vlog with B-roll
  cutaways, or a script-ordered dialogue assembly, depending on measured or explicit
  settings.
- Defaults used when there is no creator data are labelled `default` provenance and are
  intentionally neutral; they are not a hidden "travel style".
- Genre-specific detectors (e.g. sports highlights) can be added later as extra unit
  scorers without changing the plan schema.
