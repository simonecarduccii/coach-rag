"""Daily coach command, grounded (extract-then-rephrase) answers, translation, judge checks.

Everything offline; athlete contexts are invented.
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from coach_rag import ollama
from coach_rag.embeddings import HashEmbedder
from coach_rag.evidence import answer as ans
from coach_rag.evidence import cli
from coach_rag.evidence import coach as ch
from coach_rag.evidence import engine as eng
from coach_rag.evidence import evaluate as ev
from coach_rag.evidence.corpus import Article, save_articles
from coach_rag.evidence.search import EvidenceHit, EvidenceIndex

ROOT = Path(__file__).resolve().parent.parent
FAKE = {"today": "2027-03-20", "health": {"hrv": {"value": 50, "baseline_28d": 62}}}


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --- fetching the context ------------------------------------------------------------------


def test_fetch_context_local_only_and_sets_host_header():
    seen: list[Any] = []

    def opener(req: Any, timeout: float) -> _Resp:
        seen.append(req)
        return _Resp(json.dumps(FAKE).encode())

    assert ch.fetch_context(9999, opener=opener) == FAKE
    assert seen[0].full_url == "http://127.0.0.1:9999/api/data"
    assert seen[0].get_header("Host") == "127.0.0.1:9999"
    ch.fetch_context(1, host="::1", opener=opener)
    assert seen[1].full_url == "http://[::1]:1/api/data"
    with pytest.raises(ValueError, match="non-local"):
        ch.fetch_context(80, host="example.org", opener=opener)
    with pytest.raises(ch.ContextError, match="unexpected"):
        ch.fetch_context(1, opener=lambda r, timeout: _Resp(b"[1]"))

    def down(req: Any, timeout: float) -> _Resp:
        raise urllib.error.URLError("refused")

    with pytest.raises(ch.ContextError, match="not reachable"):
        ch.fetch_context(1, opener=down)


def test_load_context_falls_back_to_example_and_says_so():
    live = ch.load_context(1234, fetch=lambda port: FAKE)
    assert live.source == "running-coach" and "1234" in live.note and live.data == FAKE

    def fail(port: int) -> dict[str, Any]:
        raise ch.ContextError("down")

    fallback = ch.load_context(1234, fetch=fail)
    assert fallback.source == "example" and "ESEMPIO" in fallback.note
    assert fallback.data == json.loads(ch.EXAMPLE_CONTEXT.read_text())


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Search query: HRV guided long run\n", "HRV guided long run"),
        ('"heart rate variability training"', "heart rate variability training"),
        ("x", "domanda originale"),
        ("", "domanda originale"),
    ],
)
def test_rewrite_query(output, expected):
    prompts: list[str] = []
    got = ch.rewrite_query("domanda originale", ["sig"], lambda p: prompts.append(p) or output)
    assert got == expected and "Context signals (may be empty): sig" in prompts[0]


def test_rewrite_query_survives_ollama_errors():
    def boom(p: str) -> str:
        raise ollama.OllamaError("down")

    assert ch.rewrite_query("q a", [], boom) == "q a"


# --- grounded generation -------------------------------------------------------------------


def test_abstract_sentences_and_selection(articles):
    labelled = ans.abstract_sentences(articles[0])
    assert labelled[0] == ("PURPOSE", "To test a taper in trained runners.")
    assert (
        "CONCLUSIONS",
        "A two-week taper with reduced volume improves 10-km performance.",
    ) in labelled
    plain = ans.abstract_sentences(articles[2])
    assert all(label == "" for label, _ in plain)
    lead = Article("9", "T", "Some intro words here. RESULTS: Load went up by a lot in runners.")
    assert ans.abstract_sentences(lead)[0] == ("", "Some intro words here.")
    hits = [EvidenceHit(a, 1.0) for a in articles[:3]]
    ev_ = ans.select_evidence("taper volume performance", hits, per_study=1, max_items=2)
    assert [e.eid for e in ev_] == ["E1", "E2"] and ev_[0].pmid == "1000001"
    assert "CONCLUSION" in ev_[0].section  # results/conclusions win over methods


def test_grounded_generator_maps_ids_to_pmids(articles):
    hits = [EvidenceHit(a, 1.0) for a in articles[:3]]
    prompts: list[str] = []
    gen = ans.GroundedGenerator(
        complete=lambda p: prompts.append(p) or "Tapers help [E1]. Both agree [E1, E2]. Bad [E9]."
    )
    text = gen.write("Does a taper help?", hits, "Signals: tired")
    assert text == ("Tapers help [PMID:1000001]. Both agree [PMID:1000001]. Bad.")
    assert "[E1] (2015, rct)" in prompts[0] and "Signals: tired" in prompts[0]
    assert gen.last_evidence and gen.name.startswith("grounded-")
    assert "No study" in ans.GroundedGenerator(complete=lambda p: "").write("q", [], "")


def test_question_language_and_translation():
    assert ans.question_language("Con il mio HRV sotto la baseline, faccio il lungo?") == "Italian"
    assert ans.question_language("Should I run long on Sunday?") == "English"
    sents = ["Tapers help [PMID:1000001].", "For this athlete: rest."]
    ok = ans.translate_sentences(
        sents,
        "Italian",
        lambda p: "1. Il taper aiuta [PMID:1000001].\n2) Per questo atleta: riposo.",
    )
    assert ok == ["Il taper aiuta [PMID:1000001].", "Per questo atleta: riposo."]
    # a lost citation or a wrong line count keeps the verified English text
    assert ans.translate_sentences(sents, "Italian", lambda p: "1. Aiuta.\n2. Riposo.") == sents
    assert ans.translate_sentences(sents, "Italian", lambda p: "1. Solo una.") == sents
    assert ans.translate_sentences(sents, "English", lambda p: 1 / 0) == sents

    def boom(p: str) -> str:
        raise ollama.OllamaError("x")

    assert ans.translate_sentences(sents, "Italian", boom) == sents


def test_make_generator_grounded(monkeypatch):
    monkeypatch.setattr(ans.ollama, "is_available", lambda *a, **k: True)
    assert isinstance(ans.make_generator("auto"), ans.GroundedGenerator)
    assert isinstance(ans.make_generator("grounded"), ans.GroundedGenerator)


# --- engine translation + coach ------------------------------------------------------------


def _engine(articles, translate=None) -> eng.EvidenceEngine:
    gen = ans.GroundedGenerator(
        complete=lambda p: (
            "A two-week taper with reduced volume improves 10-km performance [E1]. "
            "Tapering doubles marathon speed by 80% [E1]. For this athlete: taper now."
        )
    )
    return eng.EvidenceEngine.from_articles(
        articles,
        HashEmbedder(),
        reranker=None,
        generator=gen,
        judge=ans.LexicalSupportJudge(),
        settings=eng.Settings(k=3),
        translate=translate,
    )


def test_engine_translates_only_verified_sentences(articles):
    seen: list[str] = []

    def translate(prompt: str) -> str:
        seen.append(prompt)
        return (
            "1. Un taper di due settimane migliora i 10 km [PMID:1000001].\n"
            "2. Per questo atleta: taper."
        )

    e = _engine(articles, translate)
    res = e.ask(
        "Il taper migliora la prestazione per me?",
        FAKE,
        drop_unsupported=True,
        search_query="taper performance",
    )
    d = res.to_dict()
    assert d["language"] == "Italian" and d["answer"].startswith("Un taper di due settimane")
    assert "doubles" not in seen[0]  # the unsupported sentence was dropped before translating
    assert d["answer_en"].startswith("A two-week taper") and "doubles" not in d["answer_en"]
    english = e.ask("Does a taper improve performance?", FAKE).to_dict()
    assert english["language"] == "English" and english["answer"] == english["answer_en"]
    assert len(seen) == 1


def test_coach_and_report(articles):
    e = _engine(articles)
    context = ch.CoachContext(json.loads(ch.EXAMPLE_CONTEXT.read_text()), "example", "ESEMPIO")
    result, query = ch.coach(e, "Faccio il taper?", context, rewrite=lambda q, s: "taper running")
    assert query == "taper running"
    report = ch.format_report(result, context, query)
    assert "Contesto: ESEMPIO" in report and "Ricerca: taper running" in report
    assert "Frasi scartate perché non supportate dall'abstract citato: 2" in report
    assert "Fonti:" in report and "pubmed.ncbi.nlm.nih.gov" in report
    assert "HRV below baseline" in report
    empty = ch.CoachContext({}, "example", "vuoto")
    e.generator = ans.GroundedGenerator(complete=lambda p: "Nothing useful [E9].")
    result, _ = ch.coach(e, "Faccio il taper?", empty, rewrite=lambda q, s: q)
    report = ch.format_report(result, empty, "q")
    assert "nessuna frase supportata" in report or "Nothing useful" in report
    assert "nessuno rilevante" in report


def test_engine_load_wires_translation(tmp_path, articles, monkeypatch):
    save_articles(articles, tmp_path / "c.jsonl")
    monkeypatch.setattr(eng, "make_reranker", lambda kind, d: None)
    e = eng.EvidenceEngine.load(tmp_path / "c.jsonl", None, "hash", "none", "grounded", "lexical")
    assert isinstance(e.generator, ans.GroundedGenerator) and e.translate is not None
    e2 = eng.EvidenceEngine.load(
        tmp_path / "c.jsonl", None, "hash", "none", "extractive", "lexical"
    )
    assert e2.translate is None


def test_cli_coach(tmp_path, articles, capsys, monkeypatch):
    save_articles(articles, tmp_path / "c.jsonl")
    monkeypatch.setattr(ollama, "is_available", lambda *a, **k: False)
    monkeypatch.setattr(ch, "rewrite_query", lambda q, s, complete=None: "taper running")
    common = [
        "--corpus",
        str(tmp_path / "c.jsonl"),
        "--index-dir",
        str(tmp_path / "i"),
        "--embedder",
        "hash",
        "--reranker",
        "none",
    ]
    assert cli.main(["coach", "--question", "Faccio il taper?", "--example", *common]) == 0
    out = capsys.readouterr().out
    assert "contesto di ESEMPIO" in out and "Fonti:" in out
    monkeypatch.setattr(
        cli, "load_context", lambda port: ch.CoachContext(FAKE, "running-coach", f"porta {port}")
    )
    assert cli.main(["coach", "--question", "taper?", "--port", "8000", "--json", *common]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["context_source"] == "running-coach" and data["search_query"] == "taper running"


# --- evaluation additions ------------------------------------------------------------------


def test_judge_calibration_and_new_summary_field(articles):
    many = articles + [
        Article(
            str(2000000 + i),
            f"T{i}",
            f"RESULTS: x. CONCLUSIONS: Finding number {i} about "
            f"topic {i} was clearly observed in this cohort.",
        )
        for i in range(10)
    ]
    cal = ev.judge_calibration(many, ans.LexicalSupportJudge(), n=5, seed=1)
    assert cal["pairs"] == 5 and cal["true_positive_rate"] == 1.0 and cal["accuracy"] >= 0.5
    assert ev.judge_calibration([], ans.LexicalSupportJudge())["accuracy"] is None
    index = EvidenceIndex(articles, HashEmbedder())
    hits = [EvidenceHit(a, 1.0) for a in articles[:2]]
    _, sents = ans.verify(
        "A two-week taper with reduced volume improves 10-km performance "
        "[PMID:1000001]. Per questo atleta: ok.",
        hits,
        ans.LexicalSupportJudge(),
    )
    res = ev.FaithfulnessResult("x", [ans.EvidenceAnswer("", sents, hits)])
    s = res.summary()
    assert s["answers_with_support"] == 1 and s["citation_coverage"] == 1.0
    assert index.articles


def test_resolve_corpus_falls_back_to_quick(tmp_path, monkeypatch):
    from coach_rag.evidence import engine as eng

    quick = tmp_path / "quick.jsonl"
    missing = tmp_path / "full.jsonl"
    monkeypatch.setattr(eng, "DEFAULT_CORPUS", missing)
    assert eng.resolve_corpus(missing, quick) == missing  # quick not there either
    quick.write_text("")
    assert eng.resolve_corpus(missing, quick) == quick
    other = tmp_path / "other.jsonl"
    assert eng.resolve_corpus(other, quick) == other
