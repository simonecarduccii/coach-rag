"""Document model and chunking: one record (workout, day, shoe, goal, note) = one chunk."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

WORKOUT_TYPES = ("long", "tempo", "intervals", "easy", "recovery", "trail", "race")


@dataclass(frozen=True)
class Document:
    """A retrievable chunk with a stable id, text for search and structured metadata."""

    id: str
    kind: str  # workout | wellness | shoe | goal | note
    text: str
    date: date | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AthleteData:
    """Raw collections in Intervals.icu-like shape, as produced by a loader."""

    activities: list[dict[str, Any]] = field(default_factory=list)
    wellness: list[dict[str, Any]] = field(default_factory=list)
    gear: list[dict[str, Any]] = field(default_factory=list)
    goals: list[dict[str, Any]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)


def classify_workout(
    name: str, description: str = "", distance_km: float = 0.0, intensity: float | None = None
) -> str:
    """Infer a workout type from free-text name/description, distance and intensity."""
    # The name is authoritative; the free-text comment is only a fallback.
    rules = [
        ("race", r"\brace\b|\bparkrun\b"),
        ("tempo", r"\btempo\b|\bthreshold\b"),  # before intervals: "Tempo 3x10min"
        ("intervals", r"\binterval|\btrack\b|\d+x\d+|\brepeats\b|\bfartlek\b|\bvo2"),
        ("long", r"\blong\b"),
        ("recovery", r"\brecovery\b|\bshakeout\b"),
        ("trail", r"\btrail\b"),
        ("easy", r"\beasy\b|\baerobic\b"),
    ]
    for text in (name.lower(), description.lower()):
        for wtype, pattern in rules:
            if re.search(pattern, text):
                return wtype
    if distance_km >= 18:
        return "long"
    if intensity is not None and intensity >= 85:
        return "tempo"
    return "easy"


def _fmt_duration(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _pace(seconds: float, km: float) -> str:
    if km <= 0:
        return "n/a"
    m, s = divmod(round(seconds / km), 60)
    return f"{m}:{s:02d}"


def workout_to_document(act: dict[str, Any]) -> Document:
    """Turn one activity into a chunk with a readable sentence and metadata."""
    start = datetime.fromisoformat(act["start_date_local"])
    km = (act.get("distance") or 0) / 1000
    moving = act.get("moving_time") or 0
    wtype = act.get("workout_type") or classify_workout(
        act.get("name", ""), act.get("description", ""), km, act.get("icu_intensity")
    )
    gear = (act.get("gear") or {}).get("name", "unknown shoes")
    pace = act.get("pace") or _pace(moving, km)
    text = (
        f'{start.date().isoformat()} {start:%A} {wtype} run "{act.get("name", "")}": '
        f"{km:.1f} km in {_fmt_duration(moving)}, avg pace {pace} /km, "
        f"avg HR {act.get('average_heartrate', 'n/a')} bpm, "
        f"max HR {act.get('max_heartrate', 'n/a')} bpm, "
        f"training load {act.get('icu_training_load', 'n/a')}. Gear: {gear}. "
        f"Athlete comment: {act.get('description') or 'none'}."
    )
    meta = {
        "workout_type": wtype,
        "distance_km": round(km, 2),
        "moving_time_s": moving,
        "pace": pace,
        "avg_hr": act.get("average_heartrate"),
        "load": act.get("icu_training_load"),
        "shoe": gear,
    }
    return Document(f"workout:{act['id']}", "workout", text, start.date(), meta)


def wellness_to_document(w: dict[str, Any]) -> Document:
    """Turn one wellness day into a chunk."""
    day = date.fromisoformat(w["id"])
    sleep_h = (w.get("sleepSecs") or 0) / 3600
    parts = [
        f"{day.isoformat()} {day:%A} wellness and recovery:",
        f"sleep {sleep_h:.1f} h (sleep score {w.get('sleepScore', 'n/a')}),",
        f"HRV {w.get('hrv', 'n/a')} ms, resting HR {w.get('restingHR', 'n/a')} bpm,",
        f"weight {w.get('weight', 'n/a')} kg, VO2max {w.get('vo2max', 'n/a')},",
        f"fitness CTL {w.get('ctl', 'n/a')}, fatigue ATL {w.get('atl', 'n/a')},",
        f"ramp rate {w.get('rampRate', 'n/a')},",
        f"subjective fatigue {w.get('fatigue', 'n/a')}/5, soreness {w.get('soreness', 'n/a')}/5.",
    ]
    if w.get("comments"):
        parts.append(f"Comment: {w['comments']}.")
    meta = {
        k: w.get(k)
        for k in ("hrv", "restingHR", "weight", "vo2max", "rampRate", "sleepScore", "ctl", "atl")
    }
    meta["sleep_h"] = round(sleep_h, 2)
    return Document(f"wellness:{w['id']}", "wellness", " ".join(parts), day, meta)


def shoe_to_document(g: dict[str, Any]) -> Document:
    """Turn one gear item into a chunk (undated)."""
    km = (g.get("distance") or 0) / 1000
    status = f"retired on {g['retired']}" if g.get("retired") else "active"
    text = (
        f'Running shoes "{g["name"]}" (gear): total mileage {km:.0f} km on this shoe, '
        f"{status}, purchased {g.get('purchased', 'unknown')}. "
        f"Usage: {g.get('notes') or 'n/a'}."
    )
    meta = {"name": g["name"], "distance_km": round(km, 1), "retired": bool(g.get("retired"))}
    return Document(f"shoe:{g['id']}", "shoe", text, None, meta)


def goal_to_document(g: dict[str, Any]) -> Document:
    """Turn one goal/race into a chunk (dated by race day, if any)."""
    when = g.get("start_date_local")
    day = date.fromisoformat(when[:10]) if when else None
    bits = [f'Goal "{g["name"]}" ({g.get("category", "GOAL")})']
    if day:
        bits.append(f"on {day.isoformat()}")
    if g.get("distance"):
        bits.append(f"distance {g['distance'] / 1000:.1f} km")
    if g.get("target_time"):
        bits.append(f"target time {g['target_time']}")
    text = ", ".join(bits) + f". {g.get('description', '')}"
    # Goals describe the future: keep them undated for filtering, store race day in metadata.
    meta = {"category": g.get("category"), "race_date": day.isoformat() if day else None}
    return Document(f"goal:{g['id']}", "goal", text, None, meta)


def note_to_document(n: dict[str, Any]) -> Document:
    """Turn one coach note into a chunk."""
    day = date.fromisoformat(n["date"])
    tags = [str(t) for t in n.get("tags", [])]
    text = f"{day.isoformat()} coach note ({n.get('author', 'coach')}): {n['text']}"
    if tags:  # tags are the coach's own topic labels: make them searchable, not just filterable
        text += f" Topics: {', '.join(tags)}."
    return Document(f"note:{n['id']}", "note", text, day, {"tags": tags})


def build_documents(data: AthleteData) -> list[Document]:
    """Chunk every record into a Document, sorted by kind then date for stable ids/order."""
    docs = [workout_to_document(a) for a in data.activities if a.get("type", "Run") == "Run"]
    docs += [wellness_to_document(w) for w in data.wellness]
    docs += [shoe_to_document(g) for g in data.gear if g.get("type", "Shoes") == "Shoes"]
    docs += [goal_to_document(g) for g in data.goals]
    docs += [note_to_document(n) for n in data.notes]
    return docs
