"""Load Intervals.icu-shaped JSON exports from a folder.

Expected files (all optional, missing ones are treated as empty):
``activities.json``, ``wellness.json``, ``gear.json``, ``goals.json``, ``notes.json``.
Each file holds a JSON list of objects using Intervals.icu field names
(``start_date_local``, ``distance`` in metres, ``moving_time`` in seconds,
``sleepSecs``, ``hrv``, ``rampRate`` ...). The same schema is produced by
``data/generate.py``, so real exports and the synthetic dataset are interchangeable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from coach_rag.documents import AthleteData, Document, build_documents

FILES = {
    "activities": "activities.json",
    "wellness": "wellness.json",
    "gear": "gear.json",
    "goals": "goals.json",
    "notes": "notes.json",
}


class LoaderError(ValueError):
    """Raised when a data folder is missing or a file is malformed."""


def _read_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LoaderError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(payload, list):
        raise LoaderError(f"{path}: expected a JSON list, got {type(payload).__name__}")
    return payload


def load_athlete_data(folder: str | Path) -> AthleteData:
    """Read all known collections from ``folder``."""
    root = Path(folder)
    if not root.is_dir():
        raise LoaderError(f"data folder not found: {root}")
    data = AthleteData(**{key: _read_list(root / name) for key, name in FILES.items()})
    if not (data.activities or data.wellness):
        raise LoaderError(f"{root}: no activities.json or wellness.json records found")
    return data


def load_documents(folder: str | Path) -> list[Document]:
    """Load a folder and chunk it into documents."""
    return build_documents(load_athlete_data(folder))
