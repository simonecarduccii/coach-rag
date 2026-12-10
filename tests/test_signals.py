"""Query parsing hints and the heuristic re-ranker signals added on top of retrieval."""

from __future__ import annotations

from datetime import date

import numpy as np

from coach_rag import cli
from coach_rag.documents import (
    AthleteData,
    Document,
    build_documents,
    classify_workout,
    note_to_document,
)
from coach_rag.embeddings import HashEmbedder
from coach_rag.loader.intervals_json import LoaderError, load_athlete_data
from coach_rag.query import parse_query
from coach_rag.rerank import HeuristicReranker, matches_intent
from coach_rag.retrieval import Hit
from coach_rag.vector_store import VectorIndex

TODAY = date(2026, 11, 30)


def _hits(docs: list[Document], ids: list[str]) -> list[Hit]:
    by_id = {d.id: d for d in docs}
    return [Hit(by_id[i], 1.0) for i in ids]


def test_month_edges_set_range_and_anchor():
    end = parse_query("What was my VO2max at the end of October?", TODAY)
    assert (end.filters.since, end.filters.until, end.anchor) == (
        date(2026, 10, 25), date(2026, 10, 31), date(2026, 10, 31))  # fmt: skip
    early = parse_query("HRV in early September", TODAY)
    assert (early.filters.since, early.filters.until) == (date(2026, 9, 1), date(2026, 9, 7))
    assert early.anchor == date(2026, 9, 1)
    plain = parse_query("intervals in December", TODAY)
    assert plain.filters.since == date(2025, 12, 1) and plain.anchor is None


def test_other_date_phrases():
    iso = parse_query("How did I sleep on 2026-11-14?", TODAY)
    assert iso.filters.since == date(2026, 11, 13) and iso.anchor == date(2026, 11, 14)
    n = parse_query("load over the last 3 weeks", TODAY)
    assert n.filters.since == date(2026, 11, 10)
    last = parse_query("tempo runs last month", TODAY)
    assert (last.filters.since, last.filters.until) == (date(2026, 10, 1), date(2026, 10, 31))
    assert parse_query("easy runs", TODAY).filters.workout_types == {"easy"}
    assert parse_query("how is my calf?", TODAY).filters.is_empty()


def test_rank_by_superlatives():
    assert parse_query("Which shoes have the most km?", TODAY).rank_by == "distance_km"
    assert parse_query("shoes with high mileage", TODAY).rank_by == "distance_km"
    assert parse_query("How was my sleep?", TODAY).rank_by is None


def test_rerank_by_metadata_orders_superlatives(docs):
    q = parse_query("Which shoes have the most km?", TODAY)
    hits = _hits(docs, ["workout:i1", "shoe:g2", "shoe:g1"])
    bonus = HeuristicReranker()._rank_by_bonus(q, hits)
    assert set(bonus) == {"shoe:g1", "shoe:g2"}  # the workout is not a shoe: no bonus
    assert bonus["shoe:g1"] > bonus["shoe:g2"]  # 800 km beats 300 km
    plain = parse_query("Which shoes do I use?", TODAY)
    assert HeuristicReranker()._rank_by_bonus(plain, hits) == {}


def test_undated_records_demoted_in_time_scoped_questions(docs):
    q = parse_query("Am I ready for a tempo run tomorrow?", TODAY)
    ranked = HeuristicReranker().rerank(q, _hits(docs, ["shoe:g2", "wellness:2026-11-28"]))
    assert ranked[0].doc.id == "wellness:2026-11-28"


def test_anchor_prefers_days_close_to_it(docs):
    q = parse_query("VO2max at the end of November?", TODAY)
    near, far = _hits(docs, ["wellness:2026-11-30", "wellness:2026-11-27"])
    rr = HeuristicReranker()
    assert rr.score(q, near, 0, 2) > rr.score(q, far, 0, 2)  # same first-stage rank


def test_note_tags_are_searchable_and_match_intents():
    note = note_to_document({"id": "n9", "date": "2026-11-15", "text": "Racer for quality days.",
                             "tags": ["shoes"]})  # fmt: skip
    assert note.text.endswith("Topics: shoes.") and note.metadata["tags"] == ["shoes"]
    assert matches_intent(note, {"shoe"}) and not matches_intent(note, {"wellness"})
    untagged = note_to_document({"id": "n0", "date": "2026-11-15", "text": "x"})
    assert "Topics" not in untagged.text


def test_vector_cache_ignores_corrupt_files(docs, tmp_path):
    emb = HashEmbedder(dim=16)
    VectorIndex.build(docs, emb, tmp_path)
    for f in tmp_path.glob("*.npy"):
        f.write_bytes(b"garbage")
    rebuilt = VectorIndex.build(docs, emb, tmp_path)
    assert rebuilt.matrix.shape == (len(docs), 16)
    for f in tmp_path.glob("*.json"):
        f.write_text('["other"]')
    assert VectorIndex.build(docs, emb, tmp_path).matrix.shape == (len(docs), 16)
    empty = VectorIndex.build([], emb, None)
    assert empty.scores("x").shape == (0,)
    assert np.isclose(np.linalg.norm(emb.embed_query("tempo")), 1.0)


def test_classify_and_format_edge_cases():
    assert classify_workout("Morning Run", "", 10, intensity=90) == "tempo"
    assert classify_workout("Saturday parkrun", "") == "race"
    act = {"id": "x", "start_date_local": "2026-11-01T07:00:00", "distance": 0,
           "moving_time": 4000, "name": "Run"}  # fmt: skip
    doc = build_documents(AthleteData(activities=[act]))[0]
    assert doc.metadata["pace"] == "n/a" and "1:06:40" in doc.text


def test_loader_rejects_non_list_and_empty(tmp_path):
    (tmp_path / "activities.json").write_text("{}")
    try:
        load_athlete_data(tmp_path)
    except LoaderError as exc:
        assert "expected a JSON list" in str(exc)
    (tmp_path / "activities.json").write_text("[]")
    try:
        load_athlete_data(tmp_path)
    except LoaderError as exc:
        assert "no activities.json" in str(exc)


def test_cli_demo_missing_data(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "SYNTHETIC_DIR", tmp_path / "missing")
    assert cli.main(["demo", "--embedder", "hash"]) == 2
    assert "generate.py" in capsys.readouterr().err
