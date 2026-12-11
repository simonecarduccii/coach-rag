"""Adapter for the athlete context that Running Coach passes in.

The context is a plain dict whose fields change over time, so the engine is not tied to
them: every key is optional, wrong types are ignored, and both shapes Running Coach uses
are understood - a current value (``{"hrv": {"value": 51, "baseline_28d": 62}}``) or a
daily series (``"health": [{"date": ..., "hrv": 51}, ...]``, from which the adapter
computes the latest value, the 28-day baseline and the 7-day minimum).

What comes out:

- ``profile()``: a small normalised dict of the facts we recognise (fitness, HRV, resting
  HR, sleep, ramp rate, VO2max, recovery, upcoming sessions, last week, goal race);
- ``signals()``: readable findings (TSB <= -20, HRV < 90% of baseline, ramp rate >= 6,
  recovery not ok, race within 28 days) used in the prompt;
- ``hints()``: search topics implied by the signals (opt-in query expansion, never used
  in the evaluation);
- ``prompt_block()``: signals + profile + small unknown scalar fields, never the raw dump
  (no weight, messages or race lists reach the model).

Keys are matched case-insensitively, ignoring ``_``/``-``/spaces, with Italian and English
aliases. Nothing is stored or logged.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

MAX_SUMMARY_CHARS = 1500
# Top-level keys that are bookkeeping or not useful (or too personal) for the prompt.
_SKIP = {
    "generatedat",
    "pageversion",
    "viewer",
    "errors",
    "rows",
    "coachmessages",
    "weight",
    "peso",
    "efficiency",
    "intensity",
    "readybydistance",
    "marathon",
    "distance",
    "today",
    "oggi",
    "note",
    "_note",
    "devices",
    "guests",
}
_ALIASES = {
    "fitness": ("fitness", "forma_fisica"),
    "health": ("health", "salute", "wellness"),
    "ctl": ("ctl", "fitness_ctl"),
    "atl": ("atl", "fatigue", "fatica"),
    "tsb": ("tsb", "form", "forma"),
    "hrv": ("hrv",),
    "resting_hr": ("resting_hr", "restinghr", "fc_riposo", "fc_a_riposo", "rhr"),
    "sleep": ("sleep_h", "sleep", "sonno", "sleep_hours", "ore_sonno"),
    "ramp": ("ramp_rate", "ramprate", "ramp"),
    "vo2max": ("vo2max", "vo2_max"),
    "recovery": ("recovery", "recupero"),
    "upcoming": ("upcoming", "prossime", "planned", "pianificate"),
    "weekly": ("weekly", "settimane", "weeks"),
    "load": ("load", "carico"),
    "goal": ("goal", "obiettivo"),
    "races": ("marathons", "maratone", "races", "gare"),
}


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


def _get(obj: Any, what: str) -> Any:
    return lookup(obj, *_ALIASES[what])


def number(value: Any) -> float | None:
    """A float from a number, a numeric string or a ``{"value": ...}`` dict."""
    if isinstance(value, Mapping):
        value = lookup(value, "value", "valore", "current", "attuale", "hours", "ore")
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


def _rows(series: Any) -> list[Mapping[str, Any]]:
    """Dict rows of a series, oldest first (sorted by ``date`` or ``week`` when present)."""
    if not isinstance(series, list):
        return []
    rows = [r for r in series if isinstance(r, Mapping)]
    return sorted(rows, key=lambda r: str(lookup(r, "date", "data", "week", "settimana") or ""))


def metric(container: Any, what: str) -> dict[str, float]:
    """``{now, baseline, min7}`` for a metric, from a series or from a current-value dict."""
    out: dict[str, float] = {}
    rows = _rows(container)
    if rows:
        values = [v for r in rows if (v := number(_get(r, what))) is not None]
        if values:
            out["now"] = values[-1]
            out["baseline"] = round(statistics.fmean(values[-28:]), 1)
            out["min7"] = min(values[-7:])
        return out
    raw = _get(container, what)
    now = number(raw)
    if now is not None:
        out["now"] = now
    for key, names in (
        ("baseline", ("baseline", "baseline28", "baseline_28d", "baseline28giorni")),
        ("min7", ("min7", "min_7d", "minimo7", "minimo_7_giorni", "min_7")),
    ):
        val = number(lookup(raw, *names))
        if val is None:  # flat: {"hrv": 51, "hrv_baseline": 62}
            val = number(lookup(container, *[f"{what}_{n}" for n in names]))
        if val is not None:
            out[key] = val
    return out


@dataclass
class AthleteContext:
    """Parsed view of the coach's dict: raw data plus derived profile, signals and hints."""

    raw: dict[str, Any] = field(default_factory=dict)
    today: date | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None, today: date | None = None) -> AthleteContext:
        raw = dict(data or {})
        return cls(raw, today or _as_date(lookup(raw, "today", "oggi", "date", "data")))

    # -- normalised facts -------------------------------------------------------------
    def fitness(self) -> dict[str, float]:
        fit = _get(self.raw, "fitness")
        rows = _rows(fit)
        latest: Any = rows[-1] if rows else fit
        out = {}
        for key in ("ctl", "atl", "tsb"):
            val = number(_get(latest, key))
            if val is not None:
                out[key] = round(val, 1)
        if "tsb" not in out and {"ctl", "atl"} <= set(out):
            out["tsb"] = round(out["ctl"] - out["atl"], 1)
        return out

    def recovery(self) -> dict[str, Any]:
        rec = _get(self.raw, "recovery")
        if isinstance(rec, str):
            return {"level": rec}
        if not isinstance(rec, Mapping):
            return {}
        out: dict[str, Any] = {}
        level = lookup(rec, "level", "livello")
        if isinstance(level, str):
            out["level"] = level
        reasons = lookup(rec, "reasons", "motivi")
        if not isinstance(reasons, list):  # Running Coach: signals [{signal, level, text}]
            sig = lookup(rec, "signals", "segnali")
            reasons = [
                lookup(s, "text", "testo") or lookup(s, "signal") if isinstance(s, Mapping) else s
                for s in (sig if isinstance(sig, list) else [])
            ]
        reasons = [str(r) for r in reasons if r]
        if reasons:
            out["reasons"] = reasons[:5]
        return out

    def upcoming(self, limit: int = 5) -> list[dict[str, Any]]:
        out = []
        for item in _rows(_get(self.raw, "upcoming"))[:limit]:
            row = {
                "date": lookup(item, "date", "data"),
                "type": lookup(item, "type", "tipo", "kind") or lookup(item, "name", "nome"),
                "km": number(lookup(item, "km", "distance_km")),
            }
            out.append({k: v for k, v in row.items() if v not in (None, "")})
        return out

    def last_week(self) -> dict[str, Any]:
        weekly = _get(self.raw, "weekly")
        rows = _rows(weekly)
        latest: Any = rows[-1] if rows else weekly
        if not isinstance(latest, Mapping):
            return {}
        keep = ("km", "long_km", "runs", "sessions", "load", "sedute")
        return {k: v for k, v in latest.items() if k in keep and number(v) is not None}

    def race(self) -> dict[str, Any]:
        """Goal race: ``{name?, date, days}`` from goal/marathons (dict, list or selection)."""
        candidates: list[Any] = []
        goal = _get(self.raw, "goal")
        candidates += goal if isinstance(goal, list) else [goal]
        races = _get(self.raw, "races")
        if isinstance(races, Mapping):  # {"selected": name, "races": [...]}
            selected = lookup(races, "selected", "selezionata")
            listed = lookup(races, "races", "gare")
            for r in listed if isinstance(listed, list) else []:
                if isinstance(r, Mapping) and (
                    lookup(r, "name", "nome") == selected or lookup(r, "registered") is True
                ):
                    candidates.append(r)
        elif isinstance(races, list):
            candidates += races
        best: dict[str, Any] = {}
        for item in candidates:
            when = _as_date(lookup(item, "date", "data", "race_date"))
            if when is None or self.today is None or when < self.today:
                continue
            days = (when - self.today).days
            if not best or days < best["days"]:
                name = lookup(item, "race", "name", "nome", "gara", "label")
                best = {"date": when.isoformat(), "days": days}
                if isinstance(name, str):
                    best["name"] = name
        return best

    def profile(self) -> dict[str, Any]:
        """Recognised facts only, in a stable shape (empty parts omitted)."""
        health = _get(self.raw, "health") or {}
        prof: dict[str, Any] = {
            "today": self.today.isoformat() if self.today else None,
            "fitness": self.fitness(),
            "hrv": metric(health, "hrv"),
            "resting_hr": metric(health, "resting_hr"),
            "sleep_h": metric(health, "sleep"),
            "ramp_rate": number(_get(self.raw, "ramp")),
            "vo2max": number(_get(self.raw, "vo2max")),
            "recovery": self.recovery(),
            "upcoming": self.upcoming(),
            "last_week": self.last_week(),
            "goal_race": self.race(),
        }
        return {k: v for k, v in prof.items() if v not in (None, {}, [])}

    def extra(self) -> dict[str, Any]:
        """Unknown top-level scalars (new fields we do not interpret yet), kept short."""
        known = {_norm(a) for names in _ALIASES.values() for a in names} | _SKIP
        return {
            k: v
            for k, v in self.raw.items()
            if isinstance(k, str)
            and _norm(k) not in known
            and isinstance(v, str | int | float)
            and len(str(v)) <= 80
        }

    # -- what the engine uses ---------------------------------------------------------
    def signals(self, lang: str = "en") -> list[str]:
        """Readable findings from recognised fields (``en`` for prompts and hints, ``it``
        for the Italian report)."""
        it = lang == "it"
        out: list[str] = []
        tsb = self.fitness().get("tsb")
        if tsb is not None and tsb <= -20:
            out.append(
                f"fatica accumulata alta (TSB {tsb:g})"
                if it
                else f"high accumulated fatigue (TSB {tsb:g})"
            )
        ramp = number(_get(self.raw, "ramp"))
        if ramp is not None and ramp >= 6:
            out.append(
                f"carico in crescita rapida (ramp rate {ramp:g})"
                if it
                else f"fast increase in training load (ramp rate {ramp:g})"
            )
        health = _get(self.raw, "health") or {}
        hrv = metric(health, "hrv")
        if "now" in hrv and hrv.get("baseline") and hrv["now"] < 0.9 * hrv["baseline"]:
            now, base = hrv["now"], hrv["baseline"]
            out.append(
                f"HRV sotto la baseline ({now:g} contro {base:g})"
                if it
                else f"HRV below baseline ({now:g} vs {base:g})"
            )
        rec = self.recovery()
        level = rec.get("level")
        if isinstance(level, str) and _norm(level) not in {"ok", "good", "buono"}:
            why = f": {', '.join(rec['reasons'])}" if rec.get("reasons") else ""
            out.append(
                f"livello di recupero '{level}'{why}" if it else f"recovery level '{level}'{why}"
            )
        days = self.days_to_race()
        if days is not None and days <= 28:
            out.append(f"gara obiettivo fra {days} giorni" if it else f"goal race in {days} days")
        return out

    def days_to_race(self) -> int | None:
        days = self.race().get("days")
        return int(days) if days is not None else None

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

    @property
    def summary(self) -> str:
        parts = [render(self.profile())]
        extra = self.extra()
        if extra:
            parts.append(render({"other": extra}))
        text = "\n".join(p for p in parts if p)
        return text if len(text) <= MAX_SUMMARY_CHARS else text[:MAX_SUMMARY_CHARS] + " ..."

    def prompt_block(self) -> str:
        """What the generator sees: derived signals first, then the normalised profile."""
        if not self.raw:
            return ""
        sig = self.signals()
        head = "Signals: " + "; ".join(sig) + "\n" if sig else ""
        return head + self.summary
