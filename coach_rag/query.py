"""Query understanding: turn a question into metadata filters and coarse intents.

Rule-based on purpose: transparent, testable, and good enough for the narrow
vocabulary of a running coach. Relative dates ("this month", "tomorrow") are
resolved against ``today``, which defaults to the last day in the dataset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from coach_rag.documents import Document

MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}

INTENT_WORDS = {
    "wellness": ("sleep", "slept", "hrv", "resting", "weight", "weigh", "vo2max", "vo2",
                 "ramp", "soreness", "ctl", "atl", "fitness", "wellness"),
    "shoe": ("shoe", "shoes", "gear", "sneaker", "retire", "km on"),
    "goal": ("goal", "race", "target", "marathon", "half"),
    "note": ("coach", "note", "advice", "recommend", "said", "say", "injury", "calf",
             "illness", "sick", "taper"),
    "readiness": ("ready", "readiness", "tomorrow", "fresh", "recovered", "should i run"),
}

TYPE_PATTERNS = {
    "long": r"\blong runs?\b|\blongest run\b",
    "tempo": r"\btempo|threshold",
    "intervals": r"\binterval|\btrack\b|\brepeats\b",
    "easy": r"\beasy (?:run|day)s?\b",
    "recovery": r"\brecovery (?:run|jog)s?\b",
    "trail": r"\btrail runs?\b",
}


@dataclass
class QueryFilters:
    """Hard metadata filters applied before ranking. Undated docs always pass date filters."""

    since: date | None = None
    until: date | None = None
    workout_types: set[str] = field(default_factory=set)

    def matches(self, doc: Document) -> bool:
        if self.workout_types and (doc.kind != "workout"
                                   or doc.metadata.get("workout_type") not in self.workout_types):
            return False
        if doc.date is None:
            return True
        if self.since and doc.date < self.since:
            return False
        return not (self.until and doc.date > self.until)

    def is_empty(self) -> bool:
        return not (self.since or self.until or self.workout_types)


@dataclass
class ParsedQuery:
    """Question plus the filters and intents extracted from it."""

    text: str
    today: date
    filters: QueryFilters
    intents: set[str]


def _month_range(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return start, nxt - timedelta(days=1)


def _date_range(q: str, today: date, intents: set[str]) -> tuple[date | None, date | None]:
    iso = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    if iso:
        days = sorted(date.fromisoformat(d) for d in iso)
        return days[0] - timedelta(days=1), days[-1]  # include "the night before"
    if m := re.search(r"\blast (\d+) (day|week)s?\b", q):
        n = int(m.group(1)) * (7 if m.group(2) == "week" else 1)
        return today - timedelta(days=n - 1), today
    if re.search(r"\b(this|last|past) week\b|\blast 7 days\b|\brecent(ly)?\b|\blately\b", q):
        return today - timedelta(days=6), today
    if "this month" in q:
        return date(today.year, today.month, 1), today
    if "last month" in q:
        prev = date(today.year, today.month, 1) - timedelta(days=1)
        return _month_range(prev.year, prev.month)
    for name, num in MONTHS.items():
        if re.search(rf"\b{name}\b", q):
            year = today.year if num <= today.month else today.year - 1
            return _month_range(year, num)
    if "readiness" in intents:
        return today - timedelta(days=3), today
    return None, None


def parse_query(question: str, today: date) -> ParsedQuery:
    """Extract date range, workout types and intents from a natural-language question."""
    q = question.lower()
    intents = {name for name, words in INTENT_WORDS.items()
               if any(re.search(rf"\b{re.escape(w)}", q) for w in words)}
    since, until = _date_range(q, today, intents)
    types: set[str] = set()
    # A type filter only makes sense when the question is about workouts themselves.
    if not intents & {"shoe", "goal", "note", "wellness", "readiness"}:
        types = {t for t, pat in TYPE_PATTERNS.items() if re.search(pat, q)}
    return ParsedQuery(question, today, QueryFilters(since, until, types), intents)
