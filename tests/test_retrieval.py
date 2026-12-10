from datetime import date

import numpy as np
import pytest

from coach_rag.bm25 import BM25Index
from coach_rag.embeddings import HashEmbedder
from coach_rag.query import QueryFilters, parse_query
from coach_rag.retrieval import Retriever, rrf_fuse
from coach_rag.text import tokenize
from coach_rag.vector_store import VectorIndex

TODAY = date(2026, 11, 30)


def test_tokenize_keeps_dates_and_paces():
    toks = tokenize("Long runs on 2026-11-14 at 4:45 /km, running")
    assert "2026-11-14" in toks and "4:45" in toks
    assert "run" in toks and "long" in toks and "on" not in toks


def test_bm25_ranks_matching_doc_first():
    idx = BM25Index(["easy run in the park", "tempo run on the track", "sleep and hrv"])
    scores = idx.scores("tempo")
    assert scores.argmax() == 1 and scores[0] == 0 and scores[2] == 0
    assert not idx.scores("unknownword").any()


def test_hash_embedder_is_deterministic_and_normalised():
    emb = HashEmbedder(dim=64)
    a = emb.embed_documents(["tempo run", "sleep score"])
    b = emb.embed_documents(["tempo run", "sleep score"])
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert emb.embed_query("tempo run") @ a[0] > emb.embed_query("tempo run") @ a[1]


def test_vector_index_cache_roundtrip(docs, tmp_path):
    emb = HashEmbedder(dim=32)
    first = VectorIndex.build(docs, emb, tmp_path)
    assert list(tmp_path.glob("*.npy"))
    second = VectorIndex.build(docs, emb, tmp_path)
    assert np.allclose(first.matrix, second.matrix) and second.ids == first.ids


def test_rrf_fusion_rewards_agreement():
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "c", "a"]], k=60))
    assert fused["b"] > fused["a"] > fused["c"] or fused["b"] > fused["c"]
    assert max(fused, key=fused.get) == "b"


@pytest.mark.parametrize("method", ["bm25", "vector", "hybrid"])
def test_search_methods_respect_filters(docs, method):
    retriever = Retriever(docs, HashEmbedder(), cache_dir=None)
    filters = QueryFilters(
        since=date(2026, 11, 1), until=date(2026, 11, 30), workout_types={"long"}
    )
    hits = retriever.search("long run", method, k=10, filters=filters)
    assert [h.doc.id for h in hits] and all(h.doc.metadata["workout_type"] == "long" for h in hits)
    assert {h.doc.id for h in hits} == {"workout:i2", "workout:i5"}


def test_search_rejects_unknown_method(docs):
    with pytest.raises(ValueError):
        Retriever(docs, HashEmbedder(), cache_dir=None).search("x", method="magic")


def test_parse_query_relative_dates_and_types():
    p = parse_query("How did my long runs trend this month?", TODAY)
    assert p.filters.since == date(2026, 11, 1) and p.filters.until == TODAY
    assert p.filters.workout_types == {"long"}
    r = parse_query("Am I ready for a tempo run tomorrow?", TODAY)
    assert "readiness" in r.intents and not r.filters.workout_types
    assert r.filters.since == date(2026, 11, 27)
    s = parse_query("Which shoes have the most km?", TODAY)
    assert "shoe" in s.intents and s.filters.is_empty()
    o = parse_query("intervals in October", TODAY)
    assert (o.filters.since, o.filters.until) == (date(2026, 10, 1), date(2026, 10, 31))
