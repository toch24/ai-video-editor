"""SQLite-backed catalog.

Each record type gets a table holding the full Pydantic model as JSON plus a few indexed
columns for lookups. Large binary data (frames, embeddings, energy curves, renders) is
stored as files under the data directory; records only hold paths to it.
"""

from __future__ import annotations

import builtins
import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_video_editor.domain.models import (
    AudioFeatures,
    EditDecision,
    EditExample,
    FeedbackEvent,
    MediaAsset,
    Project,
    ReferenceTimeline,
    Shot,
    Transcript,
)
from ai_video_editor.domain.plan import EditPlan
from ai_video_editor.domain.profile import CreatorProfile
from ai_video_editor.errors import NotFoundError
from ai_video_editor.storage.records import EvaluationRecord, RatingRecord, RenderRecord

T = TypeVar("T", bound=BaseModel)

CATALOG_VERSION = 1

# model class -> (table, indexed columns)
TABLES: dict[type[BaseModel], tuple[str, tuple[str, ...]]] = {
    Project: ("projects", ("name",)),
    MediaAsset: ("media_assets", ("project_id", "path", "content_hash", "role", "status")),
    Shot: ("shots", ("project_id", "media_asset_id")),
    Transcript: ("transcripts", ("media_asset_id",)),
    AudioFeatures: ("audio_features", ("media_asset_id",)),
    ReferenceTimeline: ("reference_timelines", ("project_id",)),
    EditDecision: ("edit_decisions", ("reference_timeline_id", "media_asset_id")),
    EditExample: ("edit_examples", ("reference_timeline_id", "feedback_event_id", "selected")),
    CreatorProfile: ("creator_profiles", ("name",)),
    EditPlan: ("edit_plans", ("project_id", "parent_plan_id")),
    FeedbackEvent: ("feedback_events", ("edit_plan_id", "profile_id")),
    RenderRecord: ("renders", ("edit_plan_id",)),
    EvaluationRecord: ("evaluations", ("run_id", "condition")),
    RatingRecord: ("ratings", ("edit_plan_id",)),
}


def _column_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if hasattr(value, "value"):  # enums
        return value.value
    return value


class Repository:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        if isinstance(self.db_path, Path):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._in_tx = 0
        self._migrate()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ schema

    def _migrate(self) -> None:
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            for table, columns in TABLES.values():
                self._conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} ("
                    "seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, "
                    "data TEXT NOT NULL)"
                )
                existing = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")}
                for col in columns:
                    if col not in existing:
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
                    self._conn.execute(
                        f"CREATE INDEX IF NOT EXISTS idx_{table}_{col} ON {table}({col})"
                    )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('catalog_version', ?)",
                (str(CATALOG_VERSION),),
            )
            self._conn.commit()

    # ------------------------------------------------------------------ transactions

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            self._in_tx += 1
            try:
                yield
            except BaseException:
                self._in_tx -= 1
                if self._in_tx == 0:
                    self._conn.rollback()
                raise
            self._in_tx -= 1
            if self._in_tx == 0:
                self._conn.commit()

    def _commit(self) -> None:
        if self._in_tx == 0:
            self._conn.commit()

    # ------------------------------------------------------------------ CRUD

    @staticmethod
    def _table(cls: type[BaseModel]) -> tuple[str, tuple[str, ...]]:
        try:
            return TABLES[cls]
        except KeyError as exc:
            raise TypeError(f"{cls.__name__} is not a catalog record type") from exc

    def save(self, obj: BaseModel) -> None:
        self.save_many([obj])

    def save_many(self, objs: Iterable[BaseModel]) -> None:
        with self._lock:
            for obj in objs:
                table, columns = self._table(type(obj))
                values = [getattr(obj, "id"), obj.model_dump_json()]  # noqa: B009
                values += [_column_value(getattr(obj, col, None)) for col in columns]
                cols = ", ".join(("id", "data", *columns))
                marks = ", ".join("?" for _ in range(2 + len(columns)))
                updates = ", ".join(f"{c}=excluded.{c}" for c in ("data", *columns))
                self._conn.execute(
                    f"INSERT INTO {table} ({cols}) VALUES ({marks}) "
                    f"ON CONFLICT(id) DO UPDATE SET {updates}",
                    values,
                )
            self._commit()

    def find(self, cls: type[T], record_id: str) -> T | None:
        table, _ = self._table(cls)
        with self._lock:
            row = self._conn.execute(
                f"SELECT data FROM {table} WHERE id = ?", (record_id,)
            ).fetchone()
        return cls.model_validate_json(row["data"]) if row else None

    def get(self, cls: type[T], record_id: str) -> T:
        obj = self.find(cls, record_id)
        if obj is None:
            raise NotFoundError(f"{cls.__name__} '{record_id}' not found")
        return obj

    def list(self, cls: type[T], **filters: Any) -> list[T]:
        table, columns = self._table(cls)
        clauses, params = [], []
        for key, value in filters.items():
            if key not in columns and key != "id":
                raise ValueError(f"{table} cannot be filtered by '{key}'")
            if isinstance(value, list | tuple | set):
                values = [_column_value(v) for v in value]
                if not values:
                    return []
                clauses.append(f"{key} IN ({', '.join('?' for _ in values)})")
                params.extend(values)
            elif value is None:
                clauses.append(f"{key} IS NULL")
            else:
                clauses.append(f"{key} = ?")
                params.append(_column_value(value))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT data FROM {table}{where} ORDER BY seq", params
            ).fetchall()
        return [cls.model_validate_json(row["data"]) for row in rows]

    def count(self, cls: type[BaseModel], **filters: Any) -> int:
        return len(self.list(cls, **filters))

    def delete(self, cls: type[BaseModel], record_id: str) -> None:
        table, _ = self._table(cls)
        with self._lock:
            self._conn.execute(f"DELETE FROM {table} WHERE id = ?", (record_id,))
            self._commit()

    def delete_where(self, cls: type[BaseModel], **filters: Any) -> int:
        table, columns = self._table(cls)
        if not filters:
            raise ValueError("delete_where requires at least one filter")
        clauses, params = [], []
        for key, value in filters.items():
            if key not in columns:
                raise ValueError(f"{table} cannot be filtered by '{key}'")
            clauses.append(f"{key} = ?")
            params.append(_column_value(value))
        with self._lock:
            cur = self._conn.execute(f"DELETE FROM {table} WHERE {' AND '.join(clauses)}", params)
            self._commit()
        return cur.rowcount

    def meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            self._commit()

    def dump(self, cls: type[BaseModel]) -> builtins.list[dict[str, Any]]:
        table, _ = self._table(cls)
        with self._lock:
            rows = self._conn.execute(f"SELECT data FROM {table} ORDER BY seq").fetchall()
        return [json.loads(row["data"]) for row in rows]
