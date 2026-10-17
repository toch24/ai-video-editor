"""Opt-in real-media tests: ``pytest -m realmedia`` (or ``AVE_REALMEDIA=1``).

They need the files fetched by ``scripts/fetch_sample_media.py`` into ``data/samples``
and never touch the network themselves. Without the files, or without opting in, every
``realmedia`` test is skipped, so the default suite stays fast and offline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


def _opted_in(config: pytest.Config) -> bool:
    if os.environ.get("AVE_REALMEDIA", "").lower() in ("1", "true", "yes"):
        return True
    return "realmedia" in (config.getoption("markexpr", default="") or "")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _opted_in(config):
        if (SAMPLES / "manifest.json").exists():
            return
        reason = "sample media missing: run `python scripts/fetch_sample_media.py`"
    else:
        reason = "real-media test: opt in with `pytest -m realmedia` (or AVE_REALMEDIA=1)"
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if item.get_closest_marker("realmedia") is not None:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def samples() -> Path:
    return SAMPLES


@pytest.fixture(scope="session")
def manifest() -> dict[str, dict]:
    data = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    return {entry["name"]: entry for entry in data["files"]}


def need(samples: Path, *names: str) -> list[Path]:
    """Paths of the named samples; skip the test if one was not fetched (e.g. licence)."""
    paths = [samples / n for n in names]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"sample(s) not fetched: {', '.join(missing)}")
    return paths
