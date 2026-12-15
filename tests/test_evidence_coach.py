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
from coach_rag.evidence.athlete import AthleteContext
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
    # the batch fails, then each sentence alone: the cited one loses its citation and stays
    solo = ans.translate_sentences(sents, "Italian", lambda p: "1. Solo una.")
    assert solo == [sents[0], "Solo una."]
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
    assert "HRV sotto la baseline (51 contro 62)" in report and "below" not in report
    assert "Decision: unclear." in report.splitlines()[4]  # fake generator gave no decision
    assert "Attenzione: nessuna frase citata" in report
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


@pytest.mark.parametrize(
    ("draft", "label", "detail", "rest"),
    [
        ("Decision: No.\nRest helps [E1].", "no", "", "Rest helps [E1]."),
        ("**Decision:** Yes\nGo [E1].", "yes", "", "Go [E1]."),
        (
            "Decision: Yes, but reduced: 20 km easy instead of 30 km.\nWhy [E2].",
            "reduced",
            "20 km easy instead of 30 km",
            "Why [E2].",
        ),
        (
            "Decision: Yes but reduced \u2014 run 60 min. Studies agree [PMID:1000001].",
            "reduced",
            "run 60 min",
            "Studies agree [PMID:1000001].",
        ),
        ("Tapers help [E1].", "unclear", "", "Tapers help [E1]."),
    ],
)
def test_parse_decision(draft, label, detail, rest):
    decision, body = ans.parse_decision(draft)
    assert (decision.label, decision.detail, body) == (label, detail, rest)


def test_decision_text():
    assert ans.Decision("no").text == "Decision: No."
    assert ans.Decision("reduced", "20 km").text == "Decision: Yes, but reduced: 20 km."
    assert ans.Decision("unclear").text == "Decision: unclear."


def test_generators_add_decision_rules(articles):
    prompts: list[str] = []
    hits = [EvidenceHit(a, 1.0) for a in articles[:2]]
    for gen in (
        ans.LLMGenerator(complete=lambda p: prompts.append(p) or "x"),
        ans.GroundedGenerator(complete=lambda p: prompts.append(p) or "x"),
    ):
        gen.write("Should I run?", hits, "Signals: tired", form="decision")
        gen.write("Should I run?", hits, "Signals: tired")
    assert ["Decision: Yes, but reduced" in p for p in prompts] == [True, False, True, False]
    assert ans.ExtractiveGenerator().write("q", hits, "", form="decision").endswith("].")


def _decision_engine(articles, translate=None) -> eng.EvidenceEngine:
    e = _engine(articles, translate)
    e.generator = ans.GroundedGenerator(
        complete=lambda p: (
            "Decision: Yes, but reduced: 20 km easy instead of 30 km.\n"
            "A two-week taper with reduced volume improves 10-km performance [E1]. "
            "Tapering doubles marathon speed by 80% [E1]. For this athlete: go easy."
        )
    )
    return e


def test_engine_decision_form_english(articles):
    res = _decision_engine(articles).ask(
        "Should I do my long run?",
        FAKE,
        drop_unsupported=True,
        search_query="taper performance",
        form="decision",
    )
    d = res.to_dict()
    assert d["decision"] == {
        "label": "reduced",
        "text": "Decision: Yes, but reduced: 20 km easy instead of 30 km.",
        "text_en": "Decision: Yes, but reduced: 20 km easy instead of 30 km.",
        "reasons_supported": True,
    }
    assert d["answer"].startswith("Decision: Yes, but reduced") and "doubles" not in d["answer"]
    # the decision line is not a cited sentence: faithfulness covers the reasons only
    assert all(not s["text"].startswith("Decision") for s in d["sentences"])
    plain = _engine(articles).ask("Should I?", FAKE).to_dict()
    assert plain["decision"] is None


def test_engine_decision_form_italian(articles):
    seen: list[str] = []

    def translate(prompt: str) -> str:
        seen.append(prompt)
        return (
            "1. Un taper di due settimane migliora i 10 km [PMID:1000001].\n"
            "2. Per questo atleta: piano.\n"
            "3. 20 km facili invece di 30 km."
        )

    res = _decision_engine(articles, translate).ask(
        "Faccio il lungo di domenica?",
        FAKE,
        drop_unsupported=True,
        search_query="taper performance",
        form="decision",
    )
    d = res.to_dict()
    assert d["decision"]["text"] == "Decisione: Sì, ma ridotto: 20 km facili invece di 30 km."
    assert d["answer"].splitlines()[0] == d["decision"]["text"]
    assert d["answer_en"].startswith("Decision: Yes, but reduced")
    assert "20 km easy" in seen[0]
    assert eng._decision_italian(ans.Decision("no"), []) == "Decisione: No."
    assert eng._decision_italian(ans.Decision("unclear"), []) == "Decisione: non chiara."


def test_signals_in_italian():
    ctx = AthleteContext.from_dict(json.loads(ch.EXAMPLE_CONTEXT.read_text()))
    assert len(ctx.signals("it")) == len(ctx.signals())
    joined = "; ".join(ctx.signals("it"))
    for word in ("fatica", "sotto la baseline", "recupero", "gara obiettivo"):
        assert word in joined


def test_load_coach_questions_and_form_summary(tmp_path, articles):
    questions, contexts = ev.load_coach_questions(
        eng.REPO_ROOT / "eval" / "evidence" / "coach_questions.json", eng.REPO_ROOT
    )
    assert len(questions) >= 10 and set(contexts) == {"affaticato", "fresco"}
    assert contexts["fresco"]["recovery"]["level"] == "ok"
    assert contexts["affaticato"]["recovery"]["level"] != "ok"

    e = _decision_engine(articles)

    def answer(q, data):
        return e.ask(q, data, search_query="taper performance", form="decision")

    res = ev.evaluate_coach_form(answer, ["a", "b"], {"x": FAKE, "y": {}}, "t", log=lambda m: None)
    summary = res.summary()
    assert summary["answers"] == 4 and summary["decision_unclear_rate"] == 0.0
    assert summary["decisions"]["x"]["reduced"] == 2 and summary["decisions"]["y"]["no"] == 0
    plain = ev.CoachFormResult("p", ev.FaithfulnessResult("p")).summary()
    assert "decisions" not in plain


def test_cli_eval_coach_offline(tmp_path, articles, capsys, monkeypatch):
    save_articles(articles, tmp_path / "c.jsonl")
    monkeypatch.setattr(ollama, "is_available", lambda *a, **k: False)
    out = tmp_path / "coach_results.json"
    code = cli.main(
        [
            "eval-coach",
            "--corpus",
            str(tmp_path / "c.jsonl"),
            "--index-dir",
            str(tmp_path / "i"),
            "--embedder",
            "hash",
            "--reranker",
            "none",
            "--judge",
            "lexical",
            "--limit",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text())
    assert data["questions"] == 2 and data["rows"][0]["answers"] == 4
    assert "faithfulness" in capsys.readouterr().out


def test_translation_moves_leading_citations_to_the_end():
    out = ans.translate_sentences(
        ["Fitness improves [PMID:1000001].", "No study [PMID:1000002]."],
        "Italian",
        lambda p: "1. [PMID:1000001] La fitness migliora.\n2. Nessuno studio [PMID:1000002].",
    )
    assert out == ["La fitness migliora [PMID:1000001].", "Nessuno studio [PMID:1000002]."]
    assert ans._citations_last("[PMID:1] [PMID:2] Testo") == "Testo [PMID:1] [PMID:2]."


def test_parse_decision_no_with_alternative():
    decision, rest = ans.parse_decision("Decision: No: 40 min easy instead.\nWhy [E1].")
    assert decision.text == "Decision: No: 40 min easy instead."
    assert rest == "Why [E1]."


def test_translation_retries_sentence_by_sentence():
    sents = ["Tapers help [PMID:1000001].", "Rest helps [PMID:1000002].", "Go easy."]
    calls: list[str] = []

    def flaky(prompt: str) -> str:
        calls.append(prompt)
        if "3. Go easy." in prompt:  # the batch reply comes back with the wrong line count
            return "1. Il taper aiuta [PMID:1000001]."
        if "Tapers" in prompt:
            return "1. Il taper aiuta [PMID:1000001]."
        if "Rest" in prompt:
            return "1. Il riposo aiuta."  # lost citation: this one stays English
        return "1. Vai piano."

    out = ans.translate_sentences(sents, "Italian", flaky)
    assert out == ["Il taper aiuta [PMID:1000001].", sents[1], "Vai piano."]
    assert len(calls) == 4


def test_verify_puts_citations_at_the_end(articles):
    hits = [EvidenceHit(a, 1.0) for a in articles[:2]]
    pmid = hits[0].article.pmid
    text, sentences = ans.verify(f"[PMID:{pmid}] Tapering helps.", hits, ans.LexicalSupportJudge())
    assert text == f"Tapering helps [PMID:{pmid}]." and sentences[0].pmids == [pmid]


def test_map_evidence_ids_handles_leading_ids():
    ev_ = [
        ans.EvidenceSentence("E1", "1000001", "a", "", 0.0),
        ans.EvidenceSentence("E2", "1000002", "b", "", 0.0),
    ]
    raw = (
        "Decision: No: rest.  \n[E1] Tapers help. [E2, E1] Rest helps.  \n"
        "Tail [E2]. For this athlete: ok."
    )
    out = ans.map_evidence_ids(raw, ev_)
    assert "Tapers help [PMID:1000001]." in out
    assert "Rest helps [PMID:1000002, PMID:1000001]." in out
    assert "Tail [PMID:1000002]. For this athlete: ok." in out
    trailing = ans.map_evidence_ids("Tapers help [E1]. Rest helps [E2].", ev_)
    assert trailing == "Tapers help [PMID:1000001]. Rest helps [PMID:1000002]."
