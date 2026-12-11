"""Shared fixtures: everything runs offline on a tiny hand-written dataset."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coach_rag.answer import ExtractiveGenerator  # noqa: E402
from coach_rag.documents import AthleteData, Document, build_documents  # noqa: E402
from coach_rag.embeddings import HashEmbedder  # noqa: E402
from coach_rag.pipeline import CoachRAG  # noqa: E402
from coach_rag.rerank import HeuristicReranker  # noqa: E402

TODAY = date(2026, 11, 30)


def _act(
    i: int, day: str, name: str, km: float, pace_s: int, hr: int, shoe: str = "Trainer"
) -> dict:
    return {
        "id": f"i{i}",
        "start_date_local": f"{day}T07:00:00",
        "type": "Run",
        "name": name,
        "description": "felt fine",
        "distance": int(km * 1000),
        "moving_time": int(km * pace_s),
        "average_heartrate": hr,
        "max_heartrate": hr + 15,
        "icu_training_load": 50,
        "gear": {"id": "g1", "name": shoe},
    }


@pytest.fixture
def athlete_data() -> AthleteData:
    return AthleteData(
        activities=[
            _act(1, "2026-10-04", "Long run", 24, 330, 148),
            _act(2, "2026-11-08", "Long run", 28, 325, 149),
            _act(3, "2026-11-26", "Tempo 3x10min", 12, 285, 162, "Racer"),
            _act(4, "2026-11-28", "Easy run", 10, 335, 140),
            _act(5, "2026-11-29", "Long run", 30, 328, 148),
        ],
        wellness=[
            {
                "id": f"2026-11-{d}",
                "sleepSecs": 7 * 3600,
                "sleepScore": 80,
                "hrv": 60 + d % 5,
                "restingHR": 47,
                "weight": 70.5,
                "vo2max": 54.0,
                "rampRate": 3.0,
            }
            for d in range(27, 31)
        ],
        gear=[
            {"id": "g1", "name": "Trainer", "type": "Shoes", "distance": 800000, "retired": None},
            {"id": "g2", "name": "Racer", "type": "Shoes", "distance": 300000, "retired": None},
        ],
        goals=[
            {
                "id": "race-a",
                "name": "Spring Marathon",
                "category": "RACE_A",
                "start_date_local": "2027-04-11",
                "distance": 42195,
                "target_time": "3:05:00",
                "description": "A race.",
            }
        ],
        notes=[
            {
                "id": "n1",
                "date": "2026-09-06",
                "text": "Calf niggle: foam roll the calf daily.",
                "tags": ["calf"],
            }
        ],
    )


@pytest.fixture
def docs(athlete_data: AthleteData) -> list[Document]:
    return build_documents(athlete_data)


@pytest.fixture
def rag(docs: list[Document]) -> CoachRAG:
    return CoachRAG.build(
        docs,
        HashEmbedder(),
        HeuristicReranker(),
        ExtractiveGenerator(),
        cache_dir=None,
        today=TODAY,
    )


@pytest.fixture
def data_dir(tmp_path: Path, athlete_data: AthleteData) -> Path:
    for name in ("activities", "wellness", "gear", "goals", "notes"):
        (tmp_path / f"{name}.json").write_text(json.dumps(getattr(athlete_data, name)))
    return tmp_path


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``@pytest.mark.ollama`` tests unless a local server has nomic-embed-text."""
    marked = [item for item in items if "ollama" in item.keywords]
    if not marked:
        return
    from coach_rag import ollama

    if ollama.is_available(ollama.EMBED_MODEL, timeout=1.0):
        return
    skip = pytest.mark.skip(reason=f"Ollama with {ollama.EMBED_MODEL} not reachable")
    for item in marked:
        item.add_marker(skip)


# --- evidence engine fixtures: invented abstracts with fake PMIDs (no real records) -------

from coach_rag.evidence.corpus import Article  # noqa: E402

FAKE_ARTICLES = [
    Article(
        "1000001",
        "Effects of a two-week taper on 10-km running performance",
        "PURPOSE: To test a taper in trained runners. METHODS: Twenty runners reduced training "
        "volume by 50% for two weeks. RESULTS: Running performance improved by 2.5%. "
        "CONCLUSIONS: A two-week taper with reduced volume improves 10-km performance.",
        2015,
        "J Fake Sport",
        ["Randomized Controlled Trial", "Journal Article"],
        ["Running", "Physical Endurance"],
    ),
    Article(
        "1000002",
        "Heart rate variability guided training in recreational runners",
        "BACKGROUND: HRV may guide training. METHODS: Forty runners trained with HRV-guided "
        "intensity. RESULTS: VO2max increased more with HRV-guided training. CONCLUSION: "
        "HRV-guided training improves aerobic fitness in recreational runners.",
        2019,
        "Fake Med Sci",
        ["Randomized Controlled Trial"],
        ["Heart Rate", "Running"],
    ),
    Article(
        "1000003",
        "Training load and running injury risk: a cohort study",
        "We followed 300 novice runners. A weekly load increase above 30% was associated with "
        "more running-related injuries. Spikes in training load predict injury.",
        2020,
        "Fake Inj Prev",
        ["Observational Study"],
        ["Athletic Injuries", "Running"],
    ),
    Article(
        "1000004",
        "Sleep extension and recovery in endurance athletes",
        "OBJECTIVE: To assess sleep extension. RESULTS: Extending sleep by 90 minutes improved "
        "perceived recovery and sprint times. CONCLUSIONS: Sleep extension aids recovery.",
        2012,
        "Fake Sleep J",
        ["Clinical Trial"],
        ["Sleep", "Athletes"],
    ),
    Article(
        "1000005",
        "Tapering strategies for endurance athletes: a meta-analysis",
        "OBJECTIVE: To pool taper studies. RESULTS: Tapers of 8 to 14 days with a 41-60% volume "
        "reduction gave the largest performance gains.",
        2007,
        "Fake Rev",
        ["Meta-Analysis", "Review"],
        ["Physical Endurance"],
    ),
    Article(
        "1000006",
        "Strength training improves running economy",
        "Heavy strength training twice weekly improved running economy by 4% in distance "
        "runners without changing body mass.",
        2016,
        "Fake Strength",
        ["Journal Article"],
        ["Resistance Training", "Running"],
    ),
    Article(
        "1000007",
        "Comment on taper studies",
        "This letter comments on taper research.",
        2021,
        "Fake Letters",
        ["Comment"],
        [],
    ),
]


@pytest.fixture
def articles() -> list[Article]:
    return [Article.from_json(a.to_json()) for a in FAKE_ARTICLES]
