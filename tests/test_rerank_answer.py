from datetime import date

from coach_rag.answer import ExtractiveGenerator, LLMGenerator, extract_citations
from coach_rag.query import parse_query
from coach_rag.rerank import HeuristicReranker, LLMReranker, parse_score
from coach_rag.retrieval import Hit

TODAY = date(2026, 11, 30)


def _hits(docs, ids):
    by_id = {d.id: d for d in docs}
    return [Hit(by_id[i], 1.0) for i in ids]


def test_heuristic_reranker_promotes_intent_kind(docs):
    q = parse_query("Which shoes have the most km?", TODAY)
    hits = _hits(docs, ["workout:i1", "workout:i2", "shoe:g1", "shoe:g2"])
    ranked = [h.doc.kind for h in HeuristicReranker().rerank(q, hits)]
    assert ranked[:2] == ["shoe", "shoe"]


def test_heuristic_reranker_prefers_recent_for_readiness(docs):
    q = parse_query("Am I ready for a tempo run tomorrow?", TODAY)
    hits = _hits(docs, ["workout:i1", "wellness:2026-11-27", "wellness:2026-11-30"])
    assert HeuristicReranker().rerank(q, hits)[0].doc.id == "wellness:2026-11-30"


def test_llm_reranker_uses_scores_with_fake_llm(docs):
    q = parse_query("calf injury advice", TODAY)

    def fake(prompt: str) -> str:
        return "9" if "Calf" in prompt else "Score: 2"

    hits = _hits(docs, ["workout:i1", "note:n1", "shoe:g1"])
    ranked = LLMReranker(complete=fake).rerank(q, hits)
    assert ranked[0].doc.id == "note:n1"
    assert parse_score("rating: 12") == 10.0 and parse_score("no idea") == 0.0


def test_extract_citations_splits_valid_and_invalid():
    text = "Good [workout:i1] and [wellness:2026-11-30], fake [workout:i999] [workout:i1]"
    valid, invalid = extract_citations(text, {"workout:i1", "wellness:2026-11-30"})
    assert valid == ["workout:i1", "wellness:2026-11-30"] and invalid == ["workout:i999"]


def test_llm_generator_drops_hallucinated_citations(docs):
    q = parse_query("long run", TODAY)
    hits = _hits(docs, ["workout:i5"])
    gen = LLMGenerator(complete=lambda p: "30 km [workout:i5] like [workout:i42].")
    ans = gen.generate(q, hits)
    assert ans.citations == ["workout:i5"] and "i42" not in ans.text


def test_extractive_generator_cites_every_source(docs):
    q = parse_query("Which shoes have the most km?", TODAY)
    hits = _hits(docs, ["shoe:g2", "shoe:g1"])
    ans = ExtractiveGenerator().generate(q, hits)
    assert set(ans.citations) == {"shoe:g1", "shoe:g2"}
    assert "Trainer" in ans.text.splitlines()[0]  # 800 km beats 300 km
