"""Build eval/questions.jsonl from the synthetic dataset.

Relevance labels are derived from *structured metadata* (dates, workout types,
note tags, shoe mileage) rather than from any retriever output, so the labels
are independent of the systems being evaluated. Re-run after regenerating data.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coach_rag.documents import Document
from coach_rag.loader.intervals_json import load_documents

TODAY = date(2026, 11, 30)


def build(docs: list[Document]) -> list[dict]:
    """Return the list of question records."""
    workouts = [d for d in docs if d.kind == "workout"]
    wellness = {d.date: d for d in docs if d.kind == "wellness"}
    notes = [d for d in docs if d.kind == "note"]
    shoes = [d for d in docs if d.kind == "shoe"]

    def wk(types: set[str], start: date, end: date) -> list[str]:
        return [
            d.id for d in workouts if d.metadata["workout_type"] in types and start <= d.date <= end
        ]

    def wl(start: date, end: date) -> list[str]:
        return [d.id for day, d in sorted(wellness.items()) if start <= day <= end]

    def tagged(*tags: str) -> list[str]:
        return [d.id for d in notes if set(tags) & set(d.metadata["tags"])]

    def last(t: str, before: date = TODAY) -> Document:
        return max(
            (d for d in workouts if d.metadata["workout_type"] == t and d.date <= before),
            key=lambda d: d.date,
        )

    all_types = {"long", "tempo", "intervals", "easy", "recovery", "trail"}
    week = (TODAY - timedelta(days=6), TODAY)
    last3 = (TODAY - timedelta(days=2), TODAY)
    nov = (date(2026, 11, 1), date(2026, 11, 30))
    octo = (date(2026, 10, 1), date(2026, 10, 31))
    sep = (date(2026, 9, 1), date(2026, 9, 30))
    last_long, last_tempo = last("long"), last("tempo")
    oct_tempo = last("tempo", date(2026, 10, 31))
    low_hrv = min(
        (d for d in wellness.values() if d.date >= date(2026, 9, 1)),
        key=lambda d: d.metadata["hrv"],
    )
    mid_nov = wellness[date(2026, 11, 15)]
    most_km = max(shoes, key=lambda d: d.metadata["distance_km"])
    worn = [d.id for d in shoes if d.metadata["distance_km"] > 600]
    goals = {d.id: d for d in docs if d.kind == "goal"}

    q = [
        ("Am I ready for a tempo run tomorrow?", wl(*last3) + wk(all_types, *last3), "readiness"),
        ("How did my long runs trend this month?", wk({"long"}, *nov), "trend"),
        ("Which shoes have the most km?", [most_km.id], "shoes"),
        ("How was my sleep last week?", wl(*week), "wellness"),
        ("What is my HRV trend over the last 7 days?", wl(*week), "wellness"),
        ("What was my fastest tempo run in October?", wk({"tempo"}, *octo), "trend"),
        ("When is my goal marathon and what is the target time?", ["goal:race-a"], "goals"),
        ("What did the coach say about my calf?", tagged("calf"), "notes"),
        ("How many interval sessions did I do in September?", wk({"intervals"}, *sep), "count"),
        ("Was my heart rate too high on easy runs this month?", wk({"easy"}, *nov), "trend"),
        (f"What did I weigh on {mid_nov.date.isoformat()}?", [mid_nov.id], "lookup"),
        (
            "What was my VO2max at the end of October?",
            wl(date(2026, 10, 28), date(2026, 10, 31)),
            "wellness",
        ),
        ("Which shoes should I retire soon because of high mileage?", worn, "shoes"),
        (f"How did my long run on {last_long.date.isoformat()} go?", [last_long.id], "lookup"),
        ("What was my ramp rate last week? Am I increasing load too fast?", wl(*week), "wellness"),
        ("What half marathon am I racing in winter?", ["goal:race-b"], "goals"),
        ("Show my track interval sessions from last month", wk({"intervals"}, *octo), "trend"),
        (
            f"How did I sleep the night before my tempo run on {oct_tempo.date.isoformat()}?",
            [
                wellness[oct_tempo.date - timedelta(days=1)].id,
                wellness[oct_tempo.date].id,
                oct_tempo.id,
            ],
            "lookup",
        ),
        ("What did the coach note about the taper?", tagged("taper"), "notes"),
        ("Was my resting heart rate elevated recently?", wl(*week), "wellness"),
        ("What recovery runs did I do this month?", wk({"recovery"}, *nov), "trend"),
        ("What was my longest run in September?", wk({"long"}, *sep), "trend"),
        ("Any coach notes about illness or fatigue?", tagged("illness", "fatigue"), "notes"),
        ("How much training load did I do in the last 7 days?", wk(all_types, *week), "count"),
        ("What weekly volume am I building towards?", ["goal:goal-vol"], "goals"),
        (
            f"What was my average heart rate on the tempo run on {last_tempo.date.isoformat()}?",
            [last_tempo.id],
            "lookup",
        ),
        (f"How was my HRV on {low_hrv.date.isoformat()}?", [low_hrv.id], "lookup"),
        ("Which shoe do I use for trail runs?", ["shoe:g3"], "shoes"),
        ("How were my interval sessions in November?", wk({"intervals"}, *nov), "trend"),
        ("Did the coach recommend a pace for my long runs?", tagged("long"), "notes"),
        ("What advice did the coach give about sleep?", tagged("sleep"), "notes"),
        ("How did my tempo runs go in September?", wk({"tempo"}, *sep), "trend"),
        (
            "Was I sick in October? How did my HRV look?",
            wl(date(2026, 10, 11), date(2026, 10, 17)) + tagged("illness"),
            "wellness",
        ),
        ("Which shoes do I wear for tempo sessions?", ["shoe:g2", *tagged("shoes")], "shoes"),
    ]
    for text, rel, _ in q:
        assert rel, f"no relevant docs for: {text}"
    assert set(goals) >= {"goal:race-a", "goal:race-b", "goal:goal-vol"}
    return [
        {"id": f"q{i:02d}", "question": text, "category": cat, "relevant": rel}
        for i, (text, rel, cat) in enumerate(q, 1)
    ]


def main() -> None:
    docs = load_documents(ROOT / "data" / "synthetic")
    rows = build(docs)
    out = ROOT / "eval" / "questions.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} questions to {out}")


if __name__ == "__main__":
    main()
