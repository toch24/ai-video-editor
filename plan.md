Personal AI Video Editor — Implementation Plan

Implementation status

Milestones 0-8 are implemented. Last full check run (from the repository root, after the real-media,
pause-tightening and FCP XML speed work below): .venv/bin/ruff check src tests scripts -> All checks passed;
.venv/bin/mypy -> no issues in 70 source files; .venv/bin/python -m pytest -q -W ignore::DeprecationWarning ->
353 passed, 18 skipped (the skips are the opt-in realmedia tests); opt-in real-media tests (.venv/bin/python -m pytest -m realmedia tests/realmedia, after
`python scripts/fetch_sample_media.py`) -> 18 passed. An end-to-end CLI smoke test on
synthetic media (two reference projects, one new project) ran import, profile build, plan, render (QA PASS),
plan edit, profile learn, re-plan, export and eval. The sections below are the original spec; this section
records what exists and what is not yet met. Test files are under tests/unit, tests/integration and
tests/realmedia.

Important: the milestone 8 criterion "demonstrate whether personalization improves over the generic baseline"
is NOT met. The evaluation harness runs and reports (smoke run: n=2 synthetic holdouts, reported as
"insufficient data"), but no real creator data has been evaluated, so no improvement is claimed.

Milestone 0 - Repository and design baseline: done.
  Built: pyproject.toml with extras (scenes, audio, transcribe, anthropic, all, dev), .env.example, config.py,
  `ave doctor`, versioned Pydantic domain models, ADRs 0001-0004, README.
  Acceptance: setup instructions in README; tests need no credentials (all provider tests use the mock);
  no media or secrets in the repo. Tests: tests/unit/test_foundation.py.

Milestone 1 - Media inventory: done.
  Built: `ave project create|list`, `ave ingest`, ffprobe metadata, content hashing, duplicate detection,
  SQLite catalog (ADR 0002), warnings for unreadable media.
  Acceptance: re-running ingest is idempotent, missing/invalid/duplicate files are covered.
  Tests: tests/integration/test_inventory.py.

Milestone 2 - Shot analysis: done (optional capabilities degrade, not fail).
  Built: `ave analyze` with cached, resumable stages (segments, visual, transcript, audio); PySceneDetect or
  FFmpeg scdet; frame sampling; sidecar .srt/.vtt or faster-whisper transcription; beat/onset analysis
  (librosa or numpy fallback); optional `ave describe` through an LLM provider.
  Acceptance: shots reference valid source ranges; analysis resumes and uses the cache; tests use tiny
  synthetic media and no network. Tests: tests/integration/test_analysis.py,
  tests/unit/test_analysis_units.py, tests/unit/test_describe.py.

Milestone 3 - Reference timeline import: done.
  Built: `ave timeline import|inspect|show|list|remove|add-render` over OTIO (otio, FCP7 XML, FCPX XML,
  CMX 3600 EDL; ADR 0001), relinking by path/name/timecode with a mapping method and confidence, warnings for
  unsupported features, rendered-only references labelled `rendered_output`.
  Acceptance: a generated sample timeline imports reproducibly; source time and timeline time are separate
  fields; unmapped clips are reported. Tests: tests/integration/test_timeline_import.py (fixture
  tests/fixtures/sample.edl). Not met for real editors: fidelity was validated on generated fixtures and an
  OTIO round trip, not on files exported by Premiere/Resolve/Final Cut themselves.

Milestone 4 - Creator profile: done.
  Built: `ave profile build|show|list|prefs`, statistics with sample counts, provenance and confidence,
  historical edit examples, human-readable report.
  Acceptance: values are computed from imported timelines; rendered-only data is labelled and not treated as
  timeline fact; empty, partial and valid projects are covered. Tests: tests/unit/test_profile.py.

Milestone 5 - Search and retrieval: done, without CLIP.
  Built: `ave search`, candidate pool, scoring (quality, query relevance, similarity to kept/rejected
  examples, novelty), bounded results with evidence.
  Acceptance: works with no LLM; the built-in colour/layout embedding is optional and failure does not break
  search. Not met: the optional CLIP/SigLIP embedding adapter was not built. Tests:
  tests/unit/test_retrieval.py.

Milestone 6 - First personalized draft edit: done.
  Built: `ave plan create|show|list|validate`, baseline planner, LLM planner behind a provider interface
  (Anthropic, local OpenAI-compatible, mock; ADR 0004), plan validation, FFmpeg renderer (hard cuts,
  crossfades, dips, speed, captions, music bed), QA report via `ave render`.
  Acceptance: a valid saved plan and draft are produced (smoke test: QA PASS); every clip references a valid
  source range (validation); profile data and examples are used when present and the planner falls back
  to neutral defaults otherwise; no model-produced commands are executed. A renderer timebase bug found in the
  smoke test is fixed with a regression test. Tests: tests/unit/test_planning.py,
  tests/integration/test_render.py. Not verified: the Anthropic adapter has never been run against the live API
  (no key, no network in tests) and has no mocked-SDK unit test; only the mock and planner paths are tested.

Milestone 7 - Human review and corrections: done.
  Built: `ave plan edit|diff`, `ave feedback apply|template|import-timeline|list`, `ave profile learn`,
  replayable corrections, revisions that keep the original, NLE round-trip re-import, shrunk preference
  adjustments (n/(n+5)), rejected-clip down-weighting.
  Acceptance: corrections persist and replay deterministically; originals are never overwritten; a later
  plan uses the learned profile (smoke test: shot-length scale x0.91 from 2 trims). Tests:
  tests/unit/test_corrections.py, tests/unit/test_preferences.py, tests/unit/test_plan_diff.py,
  tests/integration/test_nle_roundtrip.py, tests/unit/test_cli_integration.py.

Milestone 8 - Evaluation and editor integration: built; the improvement claim is not demonstrated.
  Built: `ave eval run|report|rubric|rate|ratings` (leave-one-out over four conditions with bootstrap
  intervals and sample sizes), `ave export` to otio/fcp_xml/fcpx_xml/edl with per-format losses reported
  (ADR 0001). Eval profiles are hidden from everyday planning.
  Acceptance: repeatable harness, rubric and baseline comparison exist; NLE handoff works for the formats
  above with documented losses. Not met: demonstrating improvement over the baseline (needs real creator
  data); the `corrections` condition is not strictly leave-one-out. Tests: tests/unit/test_eval_harness.py,
  tests/unit/test_eval_metrics.py, tests/integration/test_export.py.

Known limitations (carried into section 18)
  - Third-party CMX 3600 dissolves take the media from FROM CLIP (often the outgoing clip); needs real-NLE
    fixture EDLs.
  - A user-added transition on the creator's avoid list still fails validation (product decision pending).
  - feedback/diff.py re-reads the OTIO file (_side_info) because RawClip does not expose metadata hints or
    transition offsets.
  - EvaluationRecord has no params field (needs a storage schema change).
  - The planner can still pick a rejected clip when the project has too few distinct shots.
  - FCPX export drops clip speed and transitions. FCP 7 XML speed ramps and reverse playback are imported at
    average speed / forward (constant speed round-trips via Time Remap).
  - FCP 7 XML export declares the sequence timebase on every <file>, even for sources at another rate
    (not verified in a real NLE).
  - Only the first audio stream of a multi-stream file is analysed and rendered.

Real-media testing (round 3)
  Built: scripts/fetch_sample_media.py downloads 21 pinned, hash-checked sample files (about 50 MB) into
  data/samples (git-ignored) with a manifest of URL, licence and attribution; `--verify-only` never uses the
  network, `--permissive-only` skips the fair-use/CC-BY-NC test material. tests/realmedia/test_real_samples.py
  holds opt-in tests (marker `realmedia`, skipped unless selected with `-m realmedia` or AVE_REALMEDIA=1 and
  the samples exist); tests/realmedia/test_media_quirks.py rebuilds each real-world quirk from synthetic files
  and runs in the default suite. Results and timings: docs/real-media-testing.md.
  Fixed from real media: numpy beat tracker reported half tempo on real drum tracks (now numpy-dp-v2, meter
  check, beats on the attack); audio starting after the video was analysed and rendered early (decoded and
  rendered on the file clock); audio shorter than the picture leaves a marked silent tail; VFR files get a
  standard nominal fps instead of their average; anamorphic (non-square SAR) footage is sampled, thumbnailed
  and rendered at its display shape; interlaced files that OpenCV decodes as one frozen image fall back to the
  ffmpeg segmenter; frames and render intermediates inside the last GOP of an MPEG-TS file are decoded by
  decoding from the start; QA no longer flags silence from sources without sound and warns about frozen
  picture; older catalog records are re-probed on the next `ave ingest`.
  Not met: the samples are small (11 videos, 3 music tracks, 1 speech recording); no real phone VFR, HDR,
  10-bit, 4K or long-form footage; cut ground truth is PySceneDetect's own goldens plus manual checks; plain
  `.ts` files are not ingested (only .mts/.m2ts).

Pause tightening (round 3)
  Built: profiles measure pauses kept inside speech clips and pauses cut out of a take with a jump cut
  (kept_pause, removed_pause, max_kept_pause, with provenance and confidence; report rows "Pauses kept inside
  speech", "Pauses cut out (jump cut)", "Longest kept pause"). The baseline planner splits speech clips at
  pauses longer than the creator's maximum (explicit preference `ave profile prefs --max-pause` > profile >
  labelled default 0.8 s), only between transcript segments, keeping the creator's lead-in/tail at each cut;
  word timings or reliable silence ranges set where speech starts and ends. Selection budgets count lengths
  after tightening. Tests: tests/unit/test_speech_pauses.py, tests/integration/test_speech_pause_render.py.
  Not met: the LLM planner does not tighten pauses; no cut inside a transcript segment; unit outer edges and
  filler words are not yet trimmed to word timings; silence reliability rules tested only on synthetic media.

FCP 7 XML speed and plan checks (round 3)
  Built: fcp_xml export writes clip speed as Premiere's Time Remap filter (retimed in/out) on V1, V2 and the
  A1 sound copy; import reads Time Remap back into media time (ramps at average speed, reverse as forward, 0%
  or unreadable speed at 1x, each with a warning). An untouched fcp_xml export re-imports with no speed or trim
  corrections. export_plan validates the plan first. Render numeric limits (size, fps, loudness, gains, fades)
  are part of validate_plan, so `ave plan validate` catches them before a render; the CLI lists each
  validation error. Tests: tests/integration/test_interchange_fcp_speed.py, tests/unit/test_cleanup_round3.py,
  tests/unit/test_cli_round3.py. Not verified: Time Remap import/export in a real Premiere or Resolve.

1. Product goal

Build a creator-specific AI video editor that learns an individual creator’s editorial patterns from previous projects and applies those patterns to new raw footage.

This is not just an automatic clipper or a generic “make it engaging” tool. The differentiator is personalization: shot selection, clip duration, sequencing, pacing, music synchronization, transitions, talking/B-roll balance, captions, and other repeatable editorial choices.

The editor is content-type agnostic. Travel videos, vlogs, tutorials, interviews, music videos, short films and feature-length movies all go through the same pipeline. The system never branches on a genre name; it measures the properties that actually change how a video is cut (see section 2a) and learns them per creator.

The first version should be testable and local-first. Do not train a model from scratch or fine-tune an LLM in the MVP.

2. MVP definition

Support any content type from the start, through one generic editing model rather than per-genre code paths. Content type is a free-form tag on a project (e.g. “travel”, “vlog”, “film”) that only scopes which reference projects feed a creator profile, because the same creator often cuts a vlog differently from a travel montage. Typical targets range from 15-second social clips to multi-minute vlogs to long-form narrative assemblies.

The user provides:

• A folder of raw video clips.
• One or more previously edited reference videos.
• Ideally, the corresponding editor project/timeline for each reference video.

The system should:

1. Ingest and catalog the media.
2. Analyze clips into searchable shots with timestamps and metadata.
3. Parse an available reference timeline and map timeline segments to source footage where possible.
4. Derive a creator profile from measurable edit patterns and real historical examples.
5. Analyze a new footage folder.
6. Retrieve relevant clips and similar historical editing decisions.
7. Generate a structured edit plan.
8. Render a draft video.
9. Preserve enough structure to inspect and revise the edit.
10. Eventually ingest user corrections and use them as preference signals.

MVP non-goals

• Training a foundation model.
• Genre-specific feature work (e.g. sports highlight detection, multicam concert sync) before the generic model is proven.
• Perfect automatic parsing of every Premiere/Resolve project format.
• Complex motion graphics, masks, compositing, multicamera editing, or advanced color grading.
• Multiple autonomous agents.
• Kubernetes, microservices, or cloud deployment.
• Claiming the system has learned a creator’s style from final MP4s alone.

2a. Content-agnostic editing model

Different content types differ along a small number of measurable axes. The system models those axes directly, measures them from the creator’s reference timelines, and lets explicit preferences override them. No code path checks for “travel” or “vlog”.

Edit driver — what decides where cuts go:

• speech: cuts follow what people say. Selection units are sentence-aligned transcript ranges; cuts never land mid-sentence; padding before/after speech is learned. Typical of vlogs, interviews, tutorials, dialogue scenes.
• music: cuts follow a music bed. Slot lengths are snapped to the beat grid with a learned beats-per-shot ratio. Typical of travel montages, music videos, trailers.
• visual: cuts follow picture content and a learned pacing curve. Typical of B-roll sequences, silent or ambient films.
• mixed: a speech backbone with B-roll cutaways and optional visual/music interludes (e.g. a vlog with a montage intro).

The driver is inferred from reference timelines (speech coverage of the primary track, presence of a music track, cut-to-beat alignment versus chance) and from the new footage (speech coverage), and can be set explicitly.

Ordering — how selected material is sequenced:

• chronological (capture time), source (file name / position in source media), script (follow a script or outline by matching transcript text to script lines, for narrative films and scripted content), or free (the planner decides). Inferred from the rank correlation between timeline order and capture order in reference timelines.

Structure and scale:

• Shot-duration distributions per section (intro/body/outro) and a pacing curve over normalized position, so the same code produces a 20-second social cut or a 20-minute vlog.
• Overlay/cutaway rate and duration (B-roll over dialogue), jump-cut rate, transition and speed-change rates.
• Long-form material is planned in sections with a bounded candidate set per section, so a feature-length footage library never goes into one model prompt.

Selection units:

• Speech-bearing footage is cut into transcript-aligned units; non-speech footage into shot-based units trimmed to the best-quality window. Both are scored the same way (quality, relevance to the user’s instructions, similarity to the creator’s historical kept/rejected examples, novelty).

3. Architecture principles

• Modular monolith first. Separate code by domain/module, not deployable microservices.
• Deterministic media operations. Use code and media libraries for exact timestamps, cuts, audio analysis, rendering, and validation. The LLM proposes decisions; it should not directly manipulate arbitrary media files.
• Structured outputs. Define versioned Pydantic models for projects, assets, shots, timelines, edit decisions, and creator profiles.
• Reproducibility. Persist analysis results, prompts/model identifiers, edit plans, and render settings.
• Human-editable results. Keep the timeline representation independent from the renderer. Avoid making a rendered MP4 the only output.
• Graceful degradation. Timeline parsing, transcription, embeddings, and vision analysis should be optional capabilities with explicit status/errors.
• No premature fine-tuning. Start with descriptive statistics, retrieval of prior edits, explicit preferences, and user feedback.
• Privacy by default. Local files remain local unless the user explicitly configures a cloud model/API.

4. Proposed technology stack

Choose stable, actively maintained versions compatible with the development environment. Record the final choices and versions in the repository.

• Language: Python
• API: FastAPI, only if an API is useful for the first workflow; a CLI is acceptable initially.
• Data validation: Pydantic
• Media inspection, trimming, and rendering: FFmpeg and ffprobe
• Scene/cut detection: PySceneDetect
• Frame analysis: OpenCV
• Speech transcription: faster-whisper or another swappable Whisper implementation
• Audio features and beat/onset analysis: librosa, with limitations documented
• Database: SQLite for the earliest local prototype; use PostgreSQL when concurrent users/jobs or deployment justify it
• Vector retrieval: start with a replaceable embedding interface and local index; consider pgvector later
• Visual embeddings: CLIP/SigLIP through a replaceable provider interface
• Multimodal descriptions and editorial reasoning: provider-neutral interface supporting a cloud or local vision-capable model
• Timeline interchange: OpenTimelineIO where it fits; maintain a small internal timeline schema regardless
• Rendering: FFmpeg for MVP
• Tests: pytest
• Packaging: pyproject.toml; add Docker only if it solves a real development/deployment need

Do not assume a specific LLM provider. Put provider calls behind interfaces and use mocks in tests.

5. Logical architecture

CLI / optional FastAPI
        |
        v
Project and Media Ingestion
        |
        v
Analysis Pipeline
  | metadata / proxies
  | shot boundaries
  | sampled frames
  | transcripts
  | audio features
  | visual descriptions / embeddings (optional)
        |
        v
Structured Project Store
  | projects / media assets / shots
  | transcripts / features / embeddings
  | reference timelines / edit decisions
  | creator profiles / feedback events
        |
        +-------------------------------+
        |                               |
        v                               v
Style Analysis                    Clip Retrieval
  | statistics                     | semantic search
  | sequencing patterns            | quality/duration filters
  | edit examples                  | historical edit examples
        |                               |
        +---------------+---------------+
                        |
                        v
                 Editing Planner
             LLM + deterministic rules
                        |
                        v
                Validated Edit Plan
                        |
                        v
                 Timeline Compiler
                        |
                        v
                  FFmpeg Renderer
                        |
                        v
              Draft + QA Report + Plan
                        |
                        v
            User review / future corrections

These are logical modules. Do not deploy them as separate services in the MVP.

6. Domain model

Use explicit IDs and timestamps. Store source times and timeline times separately.

Project

• id
• name
• content_tags (free-form, e.g. travel, vlog, film; scope profiles only)
• footage_complete (whether unselected footage is a meaningful negative signal)
• created_at
• media_root
• status

MediaAsset

• id
• project_id
• path (normalized local path; avoid copying large source media unnecessarily)
• filename
• duration_seconds
• width, height, fps
• video_codec, audio_codec
• creation_time if available
• content_hash
• analysis_status
• error_details

Shot

A detected shot/segment within a media asset. It does not necessarily represent a camera cut if detection is disabled or unreliable.

• id
• media_asset_id
• source_start_seconds
• source_end_seconds
• representative_frame_paths
• transcript_text
• visual_description
• shot_type if known
• camera_motion if known
• quality_signals (optional, with provenance)
• embedding_ref (optional)
• analysis_status

ReferenceTimeline

• id
• project_id
• source_format
• import_status
• raw_import_path
• warnings

EditDecision

One selected source range and its use in a timeline.

• id
• reference_timeline_id
• media_asset_id
• source_start_seconds
• source_end_seconds
• timeline_start_seconds
• timeline_end_seconds
• track_type
• order_index
• transition_in / transition_out where supported
• effects_metadata as structured, versioned data
• mapping_confidence
• provenance

CreatorProfile

• id
• name
• profile_version
• explicit_preferences
• statistics
• created_at
• updated_at

FeedbackEvent

• id
• edit_plan_id
• event_type (replace, trim, reorder, keep, reject, etc.)
• original_decision
• revised_decision
• context
• created_at

Store large binary data outside the database. Database records should point to files or object storage.

7. Timeline import and source mapping

This is a critical capability, but it is also a risk area. Do not assume every editor project can be parsed perfectly.

Implement a timeline adapter interface:

• inspect_project(path) -> ProjectImportReport
• import_timeline(path) -> ReferenceTimeline
• extract_edit_decisions(timeline) -> list[EditDecision]

Start with one practical, documented format that can be exported from the user’s chosen editor. Evaluate OpenTimelineIO support and actual interchange fidelity before committing to it. If necessary, support an OTIO export as the first import path rather than parsing a proprietary project format directly.

Mapping must handle:

• File paths that have moved.
• Renamed or missing media.
• Source in/out points versus timeline positions.
• Speed changes when supported.
• Multiple tracks and audio tracks.
• Unsupported effects/transitions, reported as warnings rather than silently discarded.

If a source timeline cannot be imported, the app should still analyze the final rendered video and create a limited style profile. Clearly mark which observations came from the rendered output versus actual timeline decisions.

Do not claim to know which unused raw clips a creator rejected unless the raw footage set is known and mapped to the reference project.

8. Analysis pipeline

Make every analysis stage independently runnable, cached, and idempotent where practical.

Stage A: Media inventory

• Run ffprobe.
• Validate media readability.
• Record duration, dimensions, frame rate, codecs, audio presence, and content hash.
• Report missing or corrupt media.
• Do not transcode source media unless needed.

Stage B: Shot segmentation

• Run PySceneDetect or a configurable detector.
• Store source start/end times.
• Permit manual or alternative segmentation.
• Do not equate a detected cut with a good editorial clip.

Stage C: Frame sampling

• Sample a small number of representative frames per shot.
• Use stable paths and avoid excessive image storage.
• Keep frame sampling configurable.
• Never send full-resolution frames to a model by default when smaller images suffice.

Stage D: Transcription

• Use faster-whisper or a swappable implementation.
• Store segment-level timestamps and text.
• Word-level timestamps are optional and should only be added if the chosen implementation supports them reliably.
• Record language and errors.

Stage E: Audio analysis

• Estimate loudness, silence/low-energy regions, onsets, and potential beats.
• Treat BPM/beat estimates as noisy features, not truth.
• Keep music track analysis separate from source audio where possible.

Stage F: Visual analysis and embeddings

• Optional vision model creates structured descriptions for shots.
• Optional embedding model generates vectors for visual/semantic retrieval.
• Validate model output against a schema.
• Store provider/model/version and analysis status.
• Never make the MVP unusable just because an embedding or vision provider is unavailable.

9. Creator style engine

The style engine must distinguish measured facts from inferred preferences.

A. Explicit preferences

User-entered constraints such as:

• Target duration and aspect ratio.
• Avoid certain transitions.
• Caption preferences.
• No AI-generated B-roll.
• Music or licensing constraints.
• Preferred output resolution.

B. Descriptive statistics

Compute from imported timelines when available:

• Shot-duration distribution, including median and percentiles.
• Intro/outro duration and shot patterns.
• Hard-cut and transition frequencies.
• Number of tracks and common overlay types.
• Relative use of talking footage, B-roll, and scenic shots when classifiable.
• Approximate relationship between cuts and music beats.
• Speed changes and recurring effects where extractable.
• Typical timeline length and pacing changes across sections.

Do not hardcode example values from this plan as the creator’s actual preferences. Compute values from the user’s data and show sample counts/confidence.

C. Historical examples

Persist real editing examples with context:

• Previous shot or sequence context.
• Candidate/current shot characteristics when known.
• Chosen source range and duration.
• Adjacent shot categories.
• Music/audio context when available.
• Transition/effect information.
• Provenance and mapping confidence.

Retrieve similar examples when planning new edits. Use examples as evidence, not absolute rules.

D. Confidence and data sufficiency

For each inferred preference, track:

• Estimate/value.
• Number of observations.
• Source/provenance.
• Confidence or uncertainty.
• Profile version.

Do not imply robust style learning from one or two projects. If data is insufficient, use explicit defaults and ask the user when a decision materially affects the result.

10. Clip retrieval

Implement a retrieval interface that can combine:

• Semantic/visual similarity.
• Text/transcript similarity.
• Duration constraints.
• Asset/shot quality and usability signals.
• Duplicate/near-duplicate avoidance.
• Historical edit examples.
• User constraints.

Return a small ranked set of candidates with explanations and provenance. Do not pass an unbounded library of clips into the LLM.

For the initial MVP, simple metadata filters plus text/vision retrieval are sufficient. Avoid a complicated ranking model until you have evaluation data.

11. Editing planner

Use one planner with tools, not a multi-agent system.

Planner inputs:

• Target duration, aspect ratio, and user instructions.
• Shot catalog and relevant candidate clips.
• Transcripts and audio/beat metadata.
• Creator profile with confidence.
• Retrieved historical edit examples.
• Supported editing operations.

Planner output must conform to a versioned Pydantic schema and pass deterministic validation before rendering.

Example conceptual plan:

{
  "schema_version": 1,
  "project_id": "new-project-id",
  "target_duration_seconds": 60,
  "clips": [
    {
      "media_asset_id": "asset-123",
      "source_start_seconds": 4.2,
      "source_end_seconds": 7.8,
      "timeline_start_seconds": 0.0,
      "track": "video",
      "transition_in": {"type": "cut"},
      "rationale": "Strong establishing shot; resembles prior openings",
      "evidence_refs": ["historical-edit-17"]
    }
  ]
}

The schema is illustrative; implement a complete schema and validator. Do not trust model-produced paths, commands, timestamps, or effects.

Validation must check:

• Referenced assets exist.
• Source ranges are positive and within source duration.
• Timeline positions and durations are consistent.
• Unsupported operations are rejected or downgraded with explicit warnings.
• Target duration is within an allowed tolerance.
• No unintended gaps/overlaps on tracks unless explicitly supported.
• File paths are confined to configured project roots.
• Render commands are built from validated data, never directly from LLM-generated shell text.

The planner should explain important decisions briefly and link them to retrieved evidence where possible. Rationales are for auditability, not proof that the decision is correct.

12. Rendering and quality checks

For the MVP, render with FFmpeg.

• Use proxies or low-resolution previews for iteration.
• Normalize output dimensions, frame rate, and audio format.
• Support hard cuts first.
• Add crossfades, captions, and more complex operations only after the core path works.
• Avoid recompressing full-resolution source files during analysis.
• Keep render settings explicit and reproducible.
• Save the edit plan alongside the output.
• Generate a QA report for missing media, gaps, duration mismatch, audio clipping/silence, and render errors.

Never execute arbitrary commands supplied by the model. Compile a validated timeline into a controlled FFmpeg filter graph or a sequence of safe commands.

13. Feedback loop

After the user edits or approves a draft, capture explicit feedback:

• Kept or rejected shot.
• Trimmed source range.
• Reordered shots.
• Replaced a shot.
• Changed transition or duration.
• Changed music synchronization.
• Explicit explanation, if provided.

Start with transparent preference updates and retrieval weighting. Keep original and revised decisions for comparison. Do not automatically turn one correction into a universal rule.

Only consider fine-tuning after:

• Enough high-quality examples have been collected.
• A clear baseline exists.
• Evaluation data is held out from training.
• Fine-tuning can be shown to outperform retrieval/statistical methods.

14. Evaluation

Create a small, repeatable evaluation set early. Keep some projects out of the style-profile construction process.

Measure objective and subjective outcomes separately.

Technical checks

• Timeline parses and validates.
• Source ranges are valid.
• Render completes.
• Output duration is within tolerance.
• No missing-media references.
• Audio/video streams are readable.
• Analysis stages are reproducible.

Editorial evaluation

Ask the creator to rate draft edits on a consistent rubric:

• Similarity to their style.
• Clip choice.
• Pacing.
• Sequence/story coherence.
• Music synchronization.
• Transition/caption consistency.
• Amount of manual correction required.

Compare:

1. Generic baseline.
2. Statistics-only style profile.
3. Style profile plus historical-example retrieval.
4. Retrieval plus corrections.

The central success metric is not merely whether a video can be rendered. It is whether personalized edits need fewer corrections and are rated closer to the creator’s intended style than the baseline.

15. Suggested repository structure

personal-video-editor/
  README.md
  PLAN.md
  pyproject.toml
  .env.example
  src/
    personal_editor/
      __init__.py
      cli.py
      config.py
      domain/
        models.py
        project.py
        media.py
        shot.py
        timeline.py
        creator_profile.py
      ingest/
        inventory.py
        project_import.py
        timeline_mapping.py
      analysis/
        ffprobe.py
        scene_detection.py
        frame_sampling.py
        transcription.py
        audio_features.py
        visual_analysis.py
        embeddings.py
      storage/
        repository.py
        sqlite_repository.py
      style/
        statistics.py
        profile_builder.py
        example_retrieval.py
      retrieval/
        clips.py
      planning/
        planner.py
        schema.py
        validation.py
      rendering/
        ffmpeg_renderer.py
        qa.py
  tests/
    unit/
    integration/
    fixtures/
  data/                 # ignored by git
  outputs/              # ignored by git

This is a proposed starting point, not a requirement to create every file up front. Keep the codebase small and introduce modules only when they have a real responsibility.

16. Milestones and acceptance criteria

Milestone 0 — Repository and design baseline

Deliver:

• Repository setup and README.
• Dependency/tool checks for Python, FFmpeg, and ffprobe.
• Configuration and .env.example.
• Pydantic domain models and schema-versioning approach.
• A brief architecture decision record for timeline interchange and storage.
• Unit-test setup.

Acceptance:

• Fresh setup instructions work.
• Tests run without paid model/API credentials.
• No source media or secrets are committed.

Milestone 1 — Media inventory

Deliver:

• CLI to ingest a folder.
• ffprobe metadata extraction.
• Content hashing and duplicate detection.
• Persistent local catalog.
• Clear warnings for unreadable media.

Acceptance:

• Works on a small sample folder.
• Re-running is idempotent where possible.
• Unit tests cover missing, invalid, and duplicate files.

Milestone 2 — Shot analysis

Deliver:

• Configurable scene detection.
• Representative frame extraction.
• Optional transcription and audio features behind interfaces.
• Cached analysis status and failure reporting.

Acceptance:

• Every shot references a valid source range.
• Analysis can resume after failure.
• Tests use tiny synthetic/sample media where practical and do not require network access.

Milestone 3 — Reference timeline import

Deliver:

• One supported timeline import path.
• Timeline and edit-decision models.
• Source media relinking/reporting.
• Mapping confidence and unsupported-feature warnings.

Acceptance:

• A documented sample timeline can be imported reproducibly.
• Source in/out and timeline positions are not conflated.
• Unmapped clips are reported, not silently ignored.

Milestone 4 — Creator profile

Deliver:

• Statistical profile builder.
• Historical edit-example store.
• Profile provenance, sample counts, and confidence.
• Human-readable profile report.

Acceptance:

• Profile values are computed from actual imported data.
• Missing timeline data is clearly distinguished from inferred rendered-video patterns.
• Tests cover empty, partial, and valid projects.

Milestone 5 — Search and retrieval

Deliver:

• Metadata and transcript search.
• Optional visual embedding adapter.
• Historical edit-example retrieval.
• Ranked candidates with evidence/provenance.

Acceptance:

• Retrieval works without a paid LLM.
• Optional embedding failure does not break basic search.
• Results are bounded and relevant to the query/constraints.

Milestone 6 — First personalized draft edit (any content type)

Deliver:

• Planner interface with a mocked implementation for tests.
• One real LLM provider adapter only after the schema and baseline work.
• Validated edit-plan schema.
• FFmpeg rendering for sequential clips and hard cuts.
• Draft QA report.

Acceptance:

• Given a folder and target duration, the system produces a valid draft and saved plan.
• Every chosen clip references a valid source range.
• The plan uses creator-profile data and retrieved historical examples when available.
• It falls back safely when no relevant examples exist.
• No arbitrary model-generated shell commands are executed.

Milestone 7 — Human review and corrections

Deliver:

• Inspectable edit-plan output and a simple correction format or UI.
• Record keep/reject/trim/reorder/replace events.
• Compare a revised plan against the original.
• Update profile/retrieval preferences transparently.

Acceptance:

• Corrections persist and can be replayed/tested.
• One correction does not silently overwrite historical data.
• A subsequent planning run can use correction history.

Milestone 8 — Evaluation and editor integration

Deliver:

• Repeatable evaluation set and rubric.
• Baseline comparisons.
• Optional OTIO export or supported NLE handoff.
• Documented limitations and next-step priorities.

Acceptance:

• Demonstrate whether personalization improves over the generic baseline.
• Document unsupported effects/features.
• Do not claim automatic improvement without measured results.

17. Instructions for the coding agent

Work through the milestones incrementally. Do not attempt to implement the entire system in one pass.

At the beginning:

1. Inspect the existing repository and its conventions.
2. If this is an existing project, preserve working patterns and avoid unnecessary rewrites.
3. Summarize the current state and identify the next incomplete milestone.
4. Check installed tools and available test/runtime environment.
5. Ask only questions that block a sound decision; otherwise choose a reversible default and document it.

For each milestone:

1. State the scope and intended files.
2. Implement the smallest end-to-end slice.
3. Add tests for behavior and failure cases.
4. Run relevant tests and lint/type checks that exist.
5. Report exact commands and results; never claim a check passed unless it was run.
6. Update README and this plan with completion status, design decisions, and known limitations.
7. Do not begin the next milestone until the current acceptance criteria are met or explicitly documented as blocked.

General constraints:

• Keep changes small and reviewable.
• Prefer typed, explicit interfaces and dependency injection for external model providers.
• Avoid unnecessary frameworks and abstractions.
• Never require a paid API for unit tests.
• Do not upload private video to an external provider without explicit configuration.
• Do not commit raw footage, generated media, API keys, or personal data.
• Do not implement fine-tuning in the MVP.
• Do not build a web frontend until the CLI pipeline demonstrates value.
• Never fake timeline data, editing statistics, successful renders, or evaluation results.
• When uncertain about an editor’s project format or API, verify with a fixture/documentation before implementing the adapter.
• Keep TODOs specific and tied to a milestone.

18. Next steps

Milestones 0-8 are implemented (see "Implementation status" above). Follow-ups in priority order:

1. Evaluate on real creator data. Import 8+ real reference timelines (exported from the creator's own NLE), run `ave eval run` with several holdouts, collect blind ratings with `ave eval rubric` / `ave eval rate`, and report whether the statistics, retrieval and corrections conditions beat the baseline. Until then, no improvement claim. Include real Premiere/Resolve/Final Cut exports and EDLs as fixtures (also resolves the CMX 3600 dissolve FROM CLIP / TO CLIP question).
2. Strict leave-one-out for the corrections condition: add an exclude_project_ids filter to preferences.learn and load_examples, and recompute adjustments per evaluation run.
3. Decide the avoid-list policy for user corrections: keep the validation error or downgrade it to a warning for planner.name in {revision, nle_reimport}.
4. CLIP/SigLIP embedding adapter behind the existing embedding reference, optional extra, with failure falling back to current retrieval.
5. Word-level cut refinement for speech: partly done (pauses longer than the creator's maximum are cut between transcript segments). Still to do: trim speech unit outer edges and filler words to word timings, cut long pauses inside one long segment, and apply pause tightening in the LLM planner (planning/llm.py draft_to_placements, after checking that V2 positions and the duration budget still hold).
6. OTIO speed fidelity: constant speed now round-trips through FCP 7 XML (Premiere Time Remap); still missing: FCPX speed (timeMap/conform-rate), and speed ramps/reverse anywhere (imported as average speed / forward). Verify Time Remap in a real Premiere/Resolve and declare each <file>'s own rate in FCP 7 XML.
7. Validate the Anthropic provider against the live API in an opt-in test (skipped without a key) and add a mocked-SDK unit test for request construction, refusal and max_tokens handling.
8. Timeline adapters cleanup: expose clip metadata hints and transition in/out offsets on RawClip so feedback/diff.py can drop its second OTIO read.
9. Store evaluation parameters (EvaluationRecord.params) with a schema bump.
10. Better handling of scarce footage: when the planner must reuse a previously rejected clip, surface it prominently in the plan summary.
10a. Real media beyond the current samples: phone VFR, HDR/10-bit, 4K and long-form footage, plain `.ts` ingest, a choice of audio stream for multi-stream files, and a first-class sample-aspect-ratio field on MediaAsset so orientation inference (planning/context.py) uses the true display shape of anamorphic SD.
10b. Speech plans whose target is shorter than one unsplittable sentence fail validation under the default strict duration; the speech planner should lower its budget or warn instead.
11. Only after 1 shows a clear baseline and enough corrections exist: consider fine-tuning, with held-out evaluation (section 13). Do not build a web frontend before step 1 shows value.

Working rules from section 17 still apply to every follow-up: smallest end-to-end slice, tests for behavior and failure cases, report exact commands and results, never fake data or results.
