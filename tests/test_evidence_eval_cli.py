"""Evaluation harness, CLI and the Ollama additions (all offline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from coach_rag import ollama
from coach_rag.embeddings import HashEmbedder
from coach_rag.evidence import cli
from coach_rag.evidence import evaluate as ev
from coach_rag.evidence.answer import ExtractiveGenerator, LexicalSupportJudge
from coach_rag.evidence.collect import EvalQuestion
from coach_rag.evidence.corpus import save_articles
from coach_rag.evidence.rerank import LLMReranker
from coach_rag.evidence.search import EvidenceIndex


def _questions() -> list[EvalQuestion]:
    return [
        EvalQuestion(
            "5001",
            "to assess taper effects on running performance",
            "objective_section",
            2020,
            "Taper review",
            ["1000001", "1000005"],
            "dev",
        ),
        EvalQuestion(
            "5002",
            "to assess heart rate variability guided training",
            "objective_section",
            2020,
            "HRV review",
            ["1000002"],
            "test",
        ),
        EvalQuestion(
            "5003",
            "to examine training load and injury in runners",
            "title",
            2010,
            "Load review",
            ["1000003"],
            "test",
        ),
    ]


def test_metrics_evaluate_bootstrap_and_table(articles):
    index = EvidenceIndex(articles, HashEmbedder())
    qs = _questions()
    cfgs = [ev.RetrievalConfig("bm25", "bm25"), ev.RetrievalConfig("hybrid", "hybrid")]
    logs: list[str] = []
    res = ev.evaluate(index, qs, cfgs, log=logs.append)
    s = res[1].summary()
    assert s["n"] == 3 and 0 <= s["ndcg@10"] <= 1 and s["latency_ms_p95"] >= 0
    # review 5003 (2010) cannot retrieve its 2020 gold study: year filter applies
    assert res[0].per_query["5003"]["recall@100"] == 0.0
    assert res[0].per_query["5002"]["mrr"] == 1.0
    boot = ev.paired_bootstrap(res[1], res[0], "ndcg@10", n=200)
    assert boot["ci_low"] <= boot["diff"] <= boot["ci_high"]
    empty = ev.paired_bootstrap(ev.ConfigResult("a"), ev.ConfigResult("b"), "mrr")
    assert empty["p_not_better"] == 1.0 and ev.ConfigResult("x").summary()["latency_ms_mean"] == 0.0
    table = ev.markdown_table([s], ["config", "n", "missing"])
    assert table.splitlines()[2] == "| hybrid | 3 |  |"
    assert ev.query_metrics(["a", "b"], ["b"]) == {
        "recall@10": 1.0,
        "mrr": 0.5,
        "ndcg@10": pytest.approx(0.6309, abs=1e-4),
        "recall@100": 1.0,
    }
    with pytest.raises(ValueError, match="needs a reranker"):
        ev.run_query(index, qs[0], ev.RetrievalConfig("r", "hybrid", rerank=True))


def test_tune_on_dev_with_fake_llm(articles):
    index = EvidenceIndex(articles, HashEmbedder())
    dev = [q for q in _questions() if q.split == "dev"]
    tuned = ev.tune_on_dev(index, dev, None, rrf_grid=(10, 60), log=lambda _: None)
    assert tuned["rrf_k"] in (10, 60) and "depth" not in tuned
    rr = LLMReranker(score_fn=lambda p: 4.0 if "taper" in p.lower() else -4.0)
    tuned = ev.tune_on_dev(
        index,
        dev,
        rr,
        rrf_grid=(60,),
        depth_grid=(3, 5),
        weight_grid=(0.0, 1.0),
        log=lambda _: None,
    )
    assert tuned["depth"] in (3, 5) and tuned["weight"] in (0.0, 1.0)
    assert len(tuned["rerank_scores"]) == 4


def test_faithfulness_eval_offline(articles):
    index = EvidenceIndex(articles, HashEmbedder())
    cfg = ev.RetrievalConfig("hybrid", "hybrid")
    res = ev.evaluate_faithfulness(
        lambda q: ev.run_query(index, q, cfg),
        _questions(),
        ExtractiveGenerator(),
        LexicalSupportJudge(),
        "hybrid",
        k=3,
        log=lambda _: None,
    )
    s = res.summary()
    assert s["answers"] == 3 and s["faithfulness"] == 1.0 and s["faithfulness_lexical"] == 1.0
    assert s["citation_coverage"] == 1.0 and s["invalid_citation_rate"] == 0.0
    assert ev.answer_question("To assess X.") == (
        "What does the research show regarding the following: To assess X?"
    )
    assert ev.FaithfulnessResult("x").summary()["faithfulness"] is None


@pytest.fixture
def files(tmp_path: Path, articles) -> dict[str, Path]:
    save_articles(articles, tmp_path / "corpus.jsonl")
    with (tmp_path / "evalset.jsonl").open("w") as fh:
        for q in _questions():
            fh.write(json.dumps(q.to_json()) + "\n")
    return {
        "corpus": tmp_path / "corpus.jsonl",
        "evalset": tmp_path / "evalset.jsonl",
        "index": tmp_path / "idx",
        "root": tmp_path,
    }


def _common(files: dict[str, Path]) -> list[str]:
    return [
        "--corpus",
        str(files["corpus"]),
        "--index-dir",
        str(files["index"]),
        "--embedder",
        "hash",
    ]


def test_cli_index_and_ask(files, capsys, monkeypatch):
    monkeypatch.setattr(ollama, "is_available", lambda *a, **k: False)
    assert cli.main(["index", *_common(files)]) == 0
    assert "indexed 7 articles" in capsys.readouterr().out
    athlete = Path(__file__).resolve().parent.parent / "examples" / "athlete_context.json"
    args = [
        "ask",
        "Does a taper improve running performance?",
        *_common(files),
        "--athlete",
        str(athlete),
        "--max-year",
        "2020",
        "--study-type",
        "rct",
        "--hints",
    ]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert (
        "OK " in out
        and "PMID 1000001 (2015, rct)" in out
        and "Supported cited sentences: 100%" in out
    )
    assert cli.main([*args, "--json", "--drop-unsupported", "-k", "1"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["sources"]) == 1 and data["filters"]["study_types"] == ["rct"]
    assert cli.main(["ask", "q", "--corpus", str(files["root"] / "none.jsonl")]) == 2


def test_cli_eval_offline(files, capsys, monkeypatch):
    monkeypatch.setattr(ollama, "is_available", lambda *a, **k: False)
    monkeypatch.setattr(cli, "EVAL_DIR", files["root"] / "evalout")
    out_path = files["root"] / "results.json"
    args = [
        "eval",
        *_common(files),
        "--evalset",
        str(files["evalset"]),
        "--out",
        str(out_path),
        "--faithfulness",
        "2",
    ]
    assert cli.main([*args, "--tune"]) == 0
    res = json.loads(out_path.read_text())
    assert res["split"] == "test" and res["n_questions"] == 2
    assert [r["config"] for r in res["retrieval"]] == [
        "BM25 only (baseline)",
        "Vectors only (baseline)",
        "Hybrid BM25+vectors (RRF)",
    ]
    assert "Hybrid BM25+vectors (RRF) vs BM25 only (baseline)" in res["paired_bootstrap"]
    assert len(res["faithfulness"]) == 2 and res["faithfulness"][0]["answers"] == 2
    assert (files["root"] / "evalout" / "tuned.json").exists()
    assert cli.main(args) == 0  # second run reuses tuned.json
    assert "wrote" in capsys.readouterr().out


def test_cli_eval_with_reranker_and_errors(files, capsys, monkeypatch):
    monkeypatch.setattr(ollama, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(cli, "EVAL_DIR", files["root"] / "evalout")
    monkeypatch.setattr(ollama, "yes_no_logit", lambda p, model=None: 1.0 if "taper" in p else 0.0)
    gen: list[str] = []
    monkeypatch.setattr(
        ollama,
        "generate",
        lambda p, model=None, max_tokens=0: gen.append(p) or "Tapers help [PMID:1000001].",
    )
    out_path = files["root"] / "r.json"
    args = [
        "eval",
        *_common(files),
        "--evalset",
        str(files["evalset"]),
        "--out",
        str(out_path),
        "--faithfulness",
        "1",
    ]
    assert cli.main(args) == 0
    res = json.loads(out_path.read_text())
    assert res["retrieval"][-1]["config"].startswith("Hybrid + LLM re-rank")
    assert res["faithfulness"][0]["config"].endswith(f"llm-{ollama.LLM_MODEL}") and gen

    def boom(*a: Any, **k: Any) -> Any:
        raise ollama.OllamaError("down")

    monkeypatch.setattr(cli, "make_embedder", boom)
    assert cli.main(["index", *_common(files)]) == 3


def test_cli_fetch(monkeypatch):
    built: list[Any] = []

    class FakeCollector:
        def build(self, from_snapshot: bool = False) -> None:
            built.append(from_snapshot)

    kwargs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cli, "make_collector", lambda root, **kw: kwargs.append(kw) or FakeCollector()
    )
    assert cli.main(["fetch", "--from-snapshot"]) == 0 and built == [True]
    assert cli.main(["fetch", "--quick", "--max-reviews", "40"]) == 0 and built[-1] is False
    assert kwargs[-1] == {"quick": True, "cached_only": True, "max_reviews": 40}


# --- ollama additions ----------------------------------------------------------------------


def test_generate_turns_thinking_off_for_qwen3(monkeypatch):
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ollama, "post_json", lambda path, p, url, t: sent.append(p) or {"response": "x"}
    )
    ollama.generate("q", model="qwen3:8b")
    ollama.generate("q", model="llama3")
    assert sent[0]["think"] is False and "think" not in sent[1]


def test_yes_no_logit(monkeypatch):
    def fake(tops: list[dict[str, Any]]):
        return lambda path, p, url, t: {"logprobs": [{"top_logprobs": tops}]}

    monkeypatch.setattr(
        ollama,
        "post_json",
        fake([{"token": "Yes", "logprob": -0.1}, {"token": " no", "logprob": -2.5}]),
    )
    assert ollama.yes_no_logit("p", model="qwen3:8b") == pytest.approx(2.4)
    monkeypatch.setattr(
        ollama,
        "post_json",
        fake([{"token": "Yes", "logprob": -0.01}, {"token": "maybe", "logprob": -9.0}]),
    )
    assert ollama.yes_no_logit("p", model="m") == pytest.approx(-0.01 - (-10.0))
    monkeypatch.setattr(ollama, "post_json", fake([]))
    with pytest.raises(ollama.OllamaError, match="empty"):
        ollama.yes_no_logit("p")
    monkeypatch.setattr(ollama, "post_json", lambda *a: {"response": "yes"})
    with pytest.raises(ollama.OllamaError, match="logprobs"):
        ollama.yes_no_logit("p")
