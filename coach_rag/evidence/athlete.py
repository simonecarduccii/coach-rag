"""Adapter for the athlete context that Running Coach passes in.

The context is a plain dict whose fields change over time, so the engine is not tied to
them: every key is optional, unknown keys are kept, wrong types are ignored. Two things
come out of it:

- ``summary``: a compact, generic rendering for the answer prompt (any nested dict/list);
- ``hints``: a few search topics derived from fields we recognise (fatigue, HRV below
  baseline, high ramp rate, race soon...). Hints are opt-in for retrieval and never used
  in the evaluation.

Keys are matched case-insensitively, ignoring ``_``/``-``/spaces, with Italian and English
aliases (``sonno``/``sleep``, ``fc_riposo``/``resting_hr``...). Nothing is stored.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

MAX_SUMMARY_CHARS = 1200


def _norm(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def lookup(obj: Any, *names: str) -> Any:
    """First value in ``obj`` whose normalised key matches one of ``names``."""
    if not isinstance(obj, Mapping):
        return None
    wanted = {_norm(n) for n in names}
    for k, v in obj.items():
        if isinstance(k, str) and _norm(k) in wanted:
            return v
    return None


def number(value: Any) -> float | None:
    """A float from a number, a numeric string or a ``{"value": ...}`` dict."""
    if isinstance(value, Mapping):
        value = lookup(value, "value", "valore", "current", "attuale")
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "."))
        except ValueError:
            return None
    return None


def _as_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def render(obj: Any, depth: int = 0) -> str:
    """Generic one-line-per-field rendering of nested dicts/lists (bounded depth)."""
    pad = "  " * depth
    if isinstance(obj, Mapping):
        lines = []
        for k, v in obj.items():
            if isinstance(v, Mapping | list) and depth < 3:
                lines.append(f"{pad}{k}:")
                lines.append(render(v, depth + 1))
            else:
                lines.append(f"{pad}{k}: {v}")
        return "\n".join(line for line in lines if line.strip())
    if isinstance(obj, list):
        return "\n".join(
            f"{pad}- " + (render(x, depth + 1).strip() if isinstance(x, Mapping | list) else str(x))
            for x in obj[:10]
        )
    return f"{pad}{obj}"


@dataclass
class AthleteContext:
    """Parsed view of the coach's dict: the raw data plus derived summary and hints."""

    raw: dict[str, Any] = field(default_factory=dict)
    today: date | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None, today: date | None = None) -> AthleteContext:
        raw = dict(data or {})
        return cls(raw, today or _as_date(lookup(raw, "today", "oggi", "date", "data")))

    @property
    def summary(self) -> str:
        text = render(self.raw)
        return text if len(text) <= MAX_SUMMARY_CHARS else text[:MAX_SUMMARY_CHARS] + " ..."

    def signals(self) -> list[str]:
        """Readable findings from recognised fields (used in prompts and hints)."""
        out: list[str] = []
        fitness = lookup(self.raw, "fitness", "forma")
        tsb = number(lookup(fitness, "tsb", "form", "forma"))
        if tsb is not None and tsb <= -20:
            out.append(f"high accumulated fatigue (TSB {tsb:g})")
        ramp = number(lookup(self.raw, "ramp_rate", "ramprate", "ramp"))
        if ramp is not None and ramp >= 6:
            out.append(f"fast increase in training load (ramp rate {ramp:g})")
        health = lookup(self.raw, "health", "salute", "wellness") or {}
        hrv = lookup(health, "hrv")
        hrv_now = number(hrv)
        base = number(lookup(hrv, "baseline", "baseline28", "baseline_28d", "baseline28giorni"))
        if base is None:
            base = number(lookup(health, "hrv_baseline", "baseline", "baseline_28d"))
        if hrv_now is not None and base and hrv_now < 0.9 * base:
            out.append(f"HRV below baseline ({hrv_now:g} vs {base:g})")
        recovery = lookup(self.raw, "recovery", "recupero")
        level = lookup(recovery, "level", "livello") if isinstance(recovery, Mapping) else recovery
        if isinstance(level, str) and _norm(level) not in {"ok", "good", "buono"}:
            reasons = (
                lookup(recovery, "reasons", "motivi") if isinstance(recovery, Mapping) else None
            )
            why = (
                f": {', '.join(map(str, reasons))}" if isinstance(reasons, list) and reasons else ""
            )
            out.append(f"recovery level '{level}'{why}")
        days = self.days_to_race()
        if days is not None and 0 <= days <= 28:
            out.append(f"goal race in {days} days")
        return out

    def days_to_race(self) -> int | None:
        if self.today is None:
            return None
        best: int | None = None
        for key in ("goal", "goals", "obiettivo", "marathons", "maratone", "races", "gare"):
            items = lookup(self.raw, key)
            for item in items if isinstance(items, list) else [items]:
                when = _as_date(lookup(item, "date", "data", "race_date"))
                if when is not None and when >= self.today:
                    d = (when - self.today).days
                    best = d if best is None else min(best, d)
        return best

    def hints(self) -> list[str]:
        """Search topics implied by the signals (opt-in query expansion)."""
        text = " ".join(self.signals()).lower()
        rules = [
            ("fatigue", "fatigue recovery overreaching"),
            ("training load", "training load injury risk"),
            ("hrv", "heart rate variability guided training"),
            ("recovery level", "recovery strategies"),
            ("goal race", "tapering before competition"),
        ]
        return [topic for key, topic in rules if key in text]

    def prompt_block(self) -> str:
        """What the generator sees: derived signals first, then the raw fields."""
        if not self.raw:
            return ""
        sig = self.signals()
        head = "Signals: " + "; ".join(sig) + "\n" if sig else ""
        return head + self.summary
