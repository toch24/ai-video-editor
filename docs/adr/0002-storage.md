# ADR 0002: SQLite catalog with JSON records and file-backed binaries

Status: accepted (Milestone 0)

## Context

The MVP is a single-user, local-first CLI. Records (assets, shots, timelines, profiles,
plans, feedback) evolve quickly while the schema settles.

## Decision

- Use SQLite (stdlib `sqlite3`, WAL mode) at `$AVE_DATA_DIR/catalog.sqlite`.
- One table per record type with `id`, the full Pydantic model as JSON (`data`) and a few
  indexed columns used for lookups. Unknown fields are ignored on load, and every record
  carries `schema_version`.
- Large binaries live under `$AVE_DATA_DIR/cache/...` (frames, per-asset visual samples,
  energy curves, embeddings) and `$AVE_OUTPUTS_DIR` (renders, exports). Records store paths.
- No ORM. A small repository class (`storage/repository.py`) does upsert/get/list/delete.

## Consequences

- Zero setup, trivially inspectable, easy to back up.
- Moving to PostgreSQL later (concurrent jobs, multi-user) means re-implementing one
  repository class; the JSON payloads map directly to `jsonb`.
- Cross-record integrity is enforced in code, not by foreign keys.
