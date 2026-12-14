"""Search, re-ranking, cited answers with support checks, athlete adapter and engine API."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from coach_rag.embeddings import HashEmbedder
from coach_rag.evidence import answer as ans
from coach_rag.evidence import engine as eng
from coach_rag.evidence import rerank as rr
from coach_rag.evidence.athlete import AthleteContext, lookup, number, render
from coach_rag.evidence.search import EvidenceHit, EvidenceIndex, SearchFilters

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def index(articles) -> EvidenceIndex:
    return EvidenceIndex(articles, HashEmbedder())


# --- search --------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["bm25", "vector", "hybrid"])
def test_each_method_finds_the_taper_trial(index, method):
    hits = index.search("taper running performance", method, k=3)
    assert hits[0].article.pmid in {"1000001", "1000005"}
    assert len(hits) == 3 and hits[0].score >= hits[-1].score


def test_filters_year_study_type_and_exclude(index):
    f = SearchFilters(
        min_year=2010, max_year=2016, study_types=frozenset({"rct", "clinical_trial"})
    )
    pmids = [h.article.pmid for h in index.search("training", "hybrid", k=10, filters=f)]
    assert set(pmids) <= {"1000001", "1000004"} and pmids
    assert f.matches(index.by_pmid["1000001"]) and not f.matches(index.by_pmid["1000002"])
    ex = SearchFilters(exclude=frozenset({"1000001"}))
    assert "1000001" not in [h.article.pmid for h in index.search("taper", "bm25", 10, ex)]
    assert not ex.matches(index.by_pmid["1000001"])
    assert not SearchFilters(max_year=2000).matches(index.by_pmid["1000001"])
    assert not SearchFilters(min_year=2030).matches(index.by_pmid["1000001"])
    assert index.mask(None).all() and index.get(["1000002", "x"])[0].pmid == "1000002"
    with pytest.raises(ValueError, match="unknown study types"):
        SearchFilters(study_types=frozenset({"anecdote"}))
    with pytest.raises(ValueError, match="unknown method"):
        index.search("x", "magic")


def test_hybrid_records_stage_scores(index):
    hit = index.search("heart rate variability", "hybrid", k=1)[0]
    assert hit.article.pmid == "1000002" and {"bm25", "vector", "rrf"} <= set(hit.stages)


# --- rerank --------------------------------------------------------------------------------


def test_llm_reranker_uses_scores_and_cache(index, tmp_path):
    hits = index.search("taper", "hybrid", k=5)
    prompts: list[str] = []

    def score(prompt: str) -> float:
        prompts.append(prompt)
        return 5.0 if "Sleep extension" in prompt else -5.0

    cache = rr.ScoreCache(tmp_path / "c.json")
    r = rr.LLMReranker(depth=4, weight=0.5, cache=cache, score_fn=score, workers=2)
    out = r.rerank("does sleep help?", hits)
    assert out[0].article.pmid == "1000004" or "1000004" not in [h.article.pmid for h in hits[:4]]
    assert len(out) == len(hits) and out[4] is hits[4]  # beyond depth: untouched
    assert len(prompts) == 4 and "Question: does sleep help?" in prompts[0]
    cache.save()
    r2 = rr.LLMReranker(depth=4, cache=rr.ScoreCache(tmp_path / "c.json"), score_fn=lambda p: 1 / 0)
    assert [h.article.pmid for h in r2.rerank("does sleep help?", hits)][:1] == [
        out[0].article.pmid
    ]
    (tmp_path / "bad.json").write_text("{oops")
    assert rr.ScoreCache(tmp_path / "bad.json").data == {}
    rr.ScoreCache(None).save()  # no path: no-op


def test_make_reranker(monkeypatch, tmp_path):
    assert rr.make_reranker("none") is None
    monkeypatch.setattr(rr.ollama, "is_available", lambda *a, **k: False)
    assert rr.make_reranker("auto") is None
    r = rr.make_reranker("llm", tmp_path, depth=7, weight=2.0)
    assert isinstance(r, rr.LLMReranker) and r.depth == 7 and r.name.startswith("llm-")


# --- answers -------------------------------------------------------------------------------


def test_sentence_split_and_citation_parsing():
    text = "Tapers help [PMID:1000001]. Volume fell 50%. [PMID: 1000005, PMID:1000001] Next one."
    sents = ans.split_sentences(text)
    assert sents == [
        "Tapers help [PMID:1000001].",
        "Volume fell 50%. [PMID: 1000005, PMID:1000001]",
        "Next one.",
    ]
    assert ans.cited_pmids(sents[1]) == ["1000005", "1000001"]
    assert ans.cited_pmids("See [12345678; 23456789] and [note 3]") == ["12345678", "23456789"]
    assert ans.strip_citations("A [PMID:1000001] b [note].") == "A b [note]."


def _hits(index: EvidenceIndex, *pmids: str) -> list[EvidenceHit]:
    return [EvidenceHit(index.by_pmid[p], 1.0) for p in pmids]


def test_verify_flags_unsupported_and_hallucinated(index):
    hits = _hits(index, "1000001", "1000003")
    draft = (
        "A two-week taper improves 10-km performance by 2.5% [PMID:1000001]. "
        "Tapering doubles marathon speed by 80% [PMID:1000001]. "
        "Load spikes predict injury [PMID:1000003, PMID:9999999]. "
        "Ice baths cure everything [PMID:8888888]. "
        "For this athlete: keep it easy."
    )
    text, sents = ans.verify(draft, hits, ans.LexicalSupportJudge())
    verdicts = [(s.pmids, s.supported) for s in sents]
    assert verdicts == [
        (["1000001"], True),
        (["1000001"], False),
        (["1000003"], True),
        ([], False),
        ([], None),
    ]
    assert sents[2].invalid_pmids == ["9999999"] and "9999999" not in sents[2].text
    assert "8888888" not in text
    pruned, _ = ans.verify(draft, hits, ans.LexicalSupportJudge(), drop_unsupported=True)
    assert "doubles" not in pruned and "cure" not in pruned and "keep it easy" in pruned
    answer = ans.EvidenceAnswer(text, sents, hits)
    assert answer.faithfulness == pytest.approx(2 / 4)
    assert answer.citations == ["1000001", "1000003"] and len(answer.cited) == 4
    assert ans.EvidenceAnswer("", [], []).faithfulness is None


def test_llm_judge_and_generators(index):
    seen: list[str] = []

    def score(prompt: str) -> float:
        seen.append(prompt)
        return 2.0 if "Claim: Tapers work" in prompt else -1.0

    judge = ans.LLMSupportJudge(score_fn=score)
    art = [index.by_pmid["1000001"]]
    assert judge.judge("Tapers work", art) == (True, 2.0)
    assert judge.judge("Tapers fail", art)[0] is False and "[PMID:1000001]" in seen[0]
    hits = _hits(index, "1000001", "1000002", "1000003")
    prompts: list[str] = []
    gen = ans.LLMGenerator(complete=lambda p: prompts.append(p) or " ok [PMID:1000001]. ")
    assert gen.write("Q?", hits, "Signals: tired") == "ok [PMID:1000001]."
    assert "(2015, rct)" in prompts[0] and "Signals: tired" in prompts[0]
    gen.write("Q?", [], "")
    assert "(no studies found)" in prompts[1] and "(none)" in prompts[1]
    ext = ans.ExtractiveGenerator(max_items=3).write("Q?", hits, "")
    assert "A two-week taper with reduced volume improves 10-km performance [PMID:1000001]." in ext
    assert "Spikes in training load predict injury [PMID:1000003]." in ext
    assert "No study" in ans.ExtractiveGenerator().write("Q?", [], "")
    _, sents = ans.verify(ext, hits, ans.LexicalSupportJudge())
    assert all(s.supported for s in sents)  # quoting conclusions is always supported
    assert ans.conclusion(ans.Article("1", "T", "")) == "T"


def test_factories(monkeypatch):
    monkeypatch.setattr(ans.ollama, "is_available", lambda *a, **k: False)
    assert isinstance(ans.make_generator("auto"), ans.ExtractiveGenerator)
    assert isinstance(ans.make_judge("auto"), ans.LexicalSupportJudge)
    assert isinstance(ans.make_generator("llm"), ans.LLMGenerator)
    assert isinstance(ans.make_judge("llm"), ans.LLMSupportJudge)


# --- athlete adapter -----------------------------------------------------------------------


def test_athlete_adapter_reads_example_context():
    raw = json.loads((ROOT / "examples" / "athlete_context.json").read_text())
    ctx = AthleteContext.from_dict(raw)
    assert ctx.today == date(2027, 3, 20) and ctx.days_to_race() == 22
    sig = " | ".join(ctx.signals())
    for part in ("TSB -23", "ramp rate 7.5", "HRV below baseline (51 vs 62)", "leggero", "22 days"):
        assert part in sig
    assert ctx.hints() == [
        "fatigue recovery overreaching",
        "training load injury risk",
        "heart rate variability guided training",
        "recovery strategies",
        "tapering before competition",
    ]
    block = ctx.prompt_block()
    assert block.startswith("Signals: ") and "upcoming:" in block and "km: 30" in block


def test_athlete_adapter_is_lenient():
    assert AthleteContext.from_dict(None).prompt_block() == ""
    odd = {
        "Fitness": {"tsb": "-5"},
        "Health": {"hrv": 70, "HRV baseline": 60},
        "RampRate": "oops",
        "recovery": "ok",
        "marathons": [{"data": "2020-01-01"}, {"data": "not a date"}, "junk"],
        "new_field_from_the_future": {"a": [1, {"b": 2}]},
        "new_scalar": "x",
        "weight": {"kg": 70},
    }
    ctx = AthleteContext.from_dict(odd, today=date(2026, 1, 1))
    assert ctx.signals() == [] and ctx.hints() == [] and ctx.days_to_race() is None
    # unknown small scalars reach the prompt; nested unknowns and skipped keys do not
    assert "new_scalar: x" in ctx.summary and "new_field_from_the_future" not in ctx.summary
    assert "weight" not in ctx.summary and "kg" not in ctx.summary
    assert AthleteContext.from_dict({"recupero": {"livello": "recupero"}}).signals() == [
        "recovery level 'recupero'"
    ]
    assert lookup({"Resting HR": 5}, "resting_hr") == 5 and lookup([1], "x") is None
    assert number({"value": "4,5"}) == 4.5 and number(True) is None and number("x") is None
    assert number(None) is None and render(7) == "7"
    big = AthleteContext.from_dict({f"k{i}": "v" * 50 for i in range(60)})
    assert AthleteContext.from_dict({"recovery": "leggero"}).recovery() == {"level": "leggero"}
    assert AthleteContext.from_dict({"recovery": 3}).recovery() == {}
    assert AthleteContext.from_dict({"weekly": "x"}).last_week() == {}
    assert big.summary.endswith(" ...")


def test_athlete_adapter_reads_running_coach_series_shape():
    """Same shape as Running Coach's /api/data (lists per day), invented values."""
    days = [f"2027-03-{d:02d}" for d in range(1, 21)]
    data = {
        "today": "2027-03-20",
        "fitness": [
            {"date": d, "ctl": 50 + i, "atl": 60 + 2 * i, "form": -10 - i}
            for i, d in enumerate(days)
        ],
        "health": [{"date": d, "hrv": 60, "resting_hr": 45, "sleep_h": 7.0} for d in days[:-1]]
        + [{"date": days[-1], "hrv": 48, "resting_hr": 50, "sleep_h": None}],
        "recovery": {
            "level": "recupero",
            "advice": "x",
            "signals": [{"signal": "hrv", "level": "warn", "text": "HRV basso"}],
        },
        "upcoming": [{"id": 1, "date": "2027-03-21", "name": "Lungo", "type": "Run", "km": 28.0}],
        "weekly": [
            {"week": "2027-W10", "km": 60, "long_km": 22, "runs": 5, "load": 400},
            {"week": "2027-W11", "km": 70, "long_km": 25, "runs": 5, "load": 450},
        ],
        "marathons": {
            "selected": "Fake Marathon",
            "races": [
                {"name": "Other", "date": "2027-03-25", "registered": False},
                {"name": "Fake Marathon", "date": "2027-04-18", "registered": False},
            ],
        },
        "coach_messages": [{"text": "private"}],
        "devices": "phone",
    }
    ctx = AthleteContext.from_dict(data)
    prof = ctx.profile()
    assert prof["fitness"] == {"ctl": 69.0, "atl": 98.0, "tsb": -29.0}
    assert prof["hrv"] == {"now": 48.0, "baseline": 59.4, "min7": 48.0}
    assert prof["sleep_h"]["now"] == 7.0  # last non-missing value
    assert prof["recovery"] == {"level": "recupero", "reasons": ["HRV basso"]}
    assert prof["upcoming"] == [{"date": "2027-03-21", "type": "Run", "km": 28.0}]
    assert prof["last_week"] == {"km": 70, "long_km": 25, "runs": 5, "load": 450}
    assert prof["goal_race"] == {"date": "2027-04-18", "days": 29, "name": "Fake Marathon"}
    sig = ctx.signals()
    assert any("TSB -29" in x for x in sig) and any("HRV below baseline" in x for x in sig)
    assert not any("goal race" in x for x in sig)  # 29 days: outside the 28-day window
    block = ctx.prompt_block()
    assert "private" not in block and "phone" not in block
    flat = AthleteContext.from_dict({"health": {"hrv": 50, "hrv_baseline": 60}})
    assert flat.profile()["hrv"] == {"now": 50.0, "baseline": 60.0}
    assert AthleteContext.from_dict({"fitness": {"ctl": 40, "atl": 50}}).fitness()["tsb"] == -10


# --- engine --------------------------------------------------------------------------------


def _engine(articles, judge=None) -> eng.EvidenceEngine:
    return eng.EvidenceEngine.from_articles(
        articles,
        HashEmbedder(),
        reranker=None,
        generator=ans.ExtractiveGenerator(max_items=2),
        judge=judge or ans.LexicalSupportJudge(),
        settings=eng.Settings(k=3),
    )


def test_engine_ask_returns_verified_json(articles):
    athlete = json.loads((ROOT / "examples" / "athlete_context.json").read_text())
    res = _engine(articles).ask(
        "Should I taper before my marathon?",
        athlete,
        max_year=2020,
        study_types=["rct", "meta_analysis"],
        use_hints=True,
    )
    out = res.to_dict()
    json.dumps(out)  # serialisable
    assert {s["pmid"] for s in out["sources"]} <= {"1000001", "1000002", "1000005"}
    assert out["faithfulness"] == 1.0 and out["citations"]
    assert out["filters"] == {
        "min_year": None,
        "max_year": 2020,
        "study_types": ["meta_analysis", "rct"],
    }
    assert "tapering before competition" in out["search_hints"]
    assert out["sources"][0]["url"].startswith("https://pubmed.ncbi.nlm.nih.gov/")
    assert out["models"] == {"generator": "extractive", "judge": "lexical"}


def test_engine_with_reranker_and_module_ask(articles, monkeypatch):
    e = _engine(articles)
    e.reranker = rr.LLMReranker(depth=3, score_fn=lambda p: 3.0 if "Sleep" in p else 0.0)
    hits = e.retrieve("recovery after training", k=2)
    assert len(hits) == 2 and "llm" in hits[0].stages
    monkeypatch.setattr(eng, "_ENGINE", e)
    out = eng.ask("taper", None, k=1)
    assert len(out["sources"]) == 1 and out["search_hints"] == []


def test_engine_load_from_files(tmp_path, articles, monkeypatch):
    from coach_rag.evidence.corpus import save_articles

    save_articles(articles, tmp_path / "c.jsonl")
    monkeypatch.setattr(eng, "make_reranker", lambda kind, d: None)
    e = eng.EvidenceEngine.load(
        tmp_path / "c.jsonl", tmp_path / "idx", "hash", "none", "extractive", "lexical"
    )
    assert len(e.index.articles) == len(articles) and any((tmp_path / "idx").iterdir())
    monkeypatch.setattr(eng, "_ENGINE", None)
    monkeypatch.setattr(eng.EvidenceEngine, "load", classmethod(lambda cls: e))
    assert eng.ask("sleep")["sources"]


def test_embedding_store_embeds_only_new_articles(articles, tmp_path):
    class Counting(HashEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0

        def embed_documents(self, texts):  # type: ignore[no-untyped-def]
            self.seen += len(texts)
            return super().embed_documents(texts)

    emb, logs = Counting(), []
    EvidenceIndex(articles[:4], emb, tmp_path, log=logs.append)
    idx = EvidenceIndex(articles, emb, tmp_path)
    assert emb.seen == len(articles) and logs == ["embedded 4/4"]
    assert idx.search("heart rate variability", "vector", 1)[0].article.pmid == "1000002"
    store = next(tmp_path.glob("*.npz"))
    store.write_bytes(b"corrupt")
    EvidenceIndex(articles, emb, tmp_path)
    assert emb.seen == 2 * len(articles)
    assert EvidenceIndex([], emb).vectors.matrix.shape == (0, 1)
