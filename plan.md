Personal AI Video Editor — Implementation Plan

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

18. First task for Claude

Start with Milestone 0 only.

Inspect the repository, then propose the minimal project skeleton, dependency choices, initial domain models, test strategy, and the timeline-import decision that should be validated. If the repository is empty, create only the Milestone 0 deliverables. Do not implement later milestones yet.

After Milestone 0, report:

• Files created/changed.
• Architecture decisions and trade-offs.
• Setup/test commands run and their actual results.
• Questions or blockers.
• The exact next milestone and acceptance criteria.