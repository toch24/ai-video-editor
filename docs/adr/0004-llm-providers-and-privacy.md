# ADR 0004: LLM providers, what the model may decide, and privacy

Status: accepted (Milestone 6); frame gate added with `ave describe`.

## Context

An LLM is useful for editorial judgment (which of several similar candidates fits the
brief, how to order them, where a transition suits) but must not own timing or touch
media, and the product promise is that private footage stays local unless the user opts in.
Tests must never need a paid API.

## Decision

### Provider interface

`planning/providers/base.py` defines a small protocol: `name`, `model`, `is_local`,
`supports_images`, and `generate(system, prompt, schema, images=None)`, which returns a
validated Pydantic object or raises `ProviderError`. Callers never receive free text, shell
commands or file paths from a model. `get_provider(settings)` returns `None` when
`AVE_LLM_PROVIDER=none` (the default).

| Provider | `AVE_LLM_PROVIDER` | Notes |
| --- | --- | --- |
| Anthropic | `anthropic` | Official `anthropic` SDK (extra `anthropic`), structured outputs via `messages.parse` with the Pydantic schema as `output_format`. Default model `claude-opus-5-5` (`AVE_LLM_MODEL` overrides). `AVE_LLM_EFFORT` (low, medium, high, xhigh, max; default high) is sent as `output_config.effort` for models that accept it. For models in the adapter's supported set, the beta server-side fallback (`fallbacks="default"`) is enabled so a refusal can be served by a fallback model; the model that actually answered is recorded (`served_by`). A remaining refusal, truncation (`max_tokens`) or missing output is a `ProviderError`. `is_local = False`. |
| OpenAI-compatible | `openai_compatible` | For local servers (Ollama, LM Studio, llama.cpp, vLLM) via `AVE_OPENAI_BASE_URL`; requires `AVE_LLM_MODEL`. Requests use `response_format` json_schema. `is_local` is true only when the host is localhost/127.0.0.1/::1/0.0.0.0, so pointing it at a remote host is treated as cloud. Not a route to Claude. |
| Mock | (tests only) | Scripted, deterministic, records calls; used by the planner and describe tests. |

The model list for fallback and effort support is hard-coded in `anthropic_provider.py`
and must be revised when models change.

### What the LLM decides, and what code owns

The LLM planner (`planning/llm.py`) makes one call per section over a bounded candidate
table (`max_llm_candidates`). The model may choose: candidate ids, track (V1 or V2),
a desired duration, an in-offset for visual units, the position of a V2 cutaway, a
transition type (`cut`, `crossfade`, `dip_to_black`), and a one-sentence rationale with
example ids. The schema forbids extra fields.

Deterministic code owns everything else: which units exist and their source ranges;
trimming speech to whole sentences; clamping durations to the unit and to the creator's
minimum shot; snapping cuts to the beat grid (music driver); transition durations (from
the profile); fitting total length to the target; the music bed;
unknown or duplicate ids (skipped with a warning); plan validation; and rendering with
FFmpeg. No model output is executed, and no model produces timestamps that reach the
timeline unchecked.

### Fallback

- No provider configured with `--planner auto`: the baseline planner runs. With
  `--planner llm`: error "no LLM provider configured".
- A `ProviderError` during planning: warning added, baseline planner used.
- The model's plan fails validation: the errors are fed back for one more attempt
  (`max_attempts=2`); if it still fails, the baseline plan is used, with a warning.
- The final plan is validated again by `make_plan`; an invalid plan is never saved.

### Prompt contents and privacy

The prompt is JSON with: the brief (target duration, driver, ordering, instructions,
output size, section), a statistical summary of the creator profile with provenance and
confidence, up to 12 selected historical examples (ids, category, durations, transition,
text up to 120 characters), and the candidate table (id, kind, file **name**, order,
duration, score, explanation, transcript text up to 240 characters, shot description up
to 160 characters, similar-example ids). It contains no file paths, no hashes and no
frames. File names and transcript text can still be sensitive; with a cloud provider they
leave the machine. When a non-local provider is used, the plan notes
"planning prompt sent to <provider> (<model>)".

Frames are used only by `ave describe`. `describe_project` refuses when the provider
cannot read images, and refuses for a non-local provider unless
`AVE_ALLOW_FRAME_UPLOAD=true`. The default is false. Planning never sends frames.

Credentials are read from the environment/`.env` as secrets (`SecretStr`), and `.env` is
not part of the repository. A `.env` picked up from the working directory is not trusted
to change what runs or where data goes: `AVE_FFMPEG`, `AVE_FFPROBE`, `AVE_LLM_PROVIDER`,
`AVE_OPENAI_BASE_URL` and `AVE_ALLOW_FRAME_UPLOAD` from it are ignored with a warning
unless `AVE_TRUST_DOTENV=true` is set in the real environment or `AVE_ENV_FILE` names the
file. Loopback model servers are contacted without any HTTP proxy.

### Reproducibility

`EditPlan.planner` (`PlannerInfo`) stores planner name and version, provider, model (the
served model when a fallback answered), a prompt hash (first 16 hex characters of
SHA-256 over system + prompt, one per call, comma-separated), seed, profile id and
version, and the ablation conditions. The prompt text itself is not stored. LLM output is
not guaranteed identical across runs (the local provider sets temperature 0; the Anthropic
adapter does not claim determinism), so the plan JSON, not a re-run, is the record of
what was produced. Corrections and exports operate on the stored plan.

## Consequences

- With no configuration, nothing leaves the machine and all tests run offline.
- The LLM can only choose among validated candidates, so a bad answer degrades to
  baseline behaviour rather than to a broken render.
- Candidate file names and transcript snippets are sent to cloud providers; users who need
  stricter privacy should use a local server. Redacting file names is possible future work.
- The Anthropic adapter has not been exercised against the live API in this repository's
  tests; request construction and error handling are unverified until an opt-in live test
  or a mocked-SDK test is added.
