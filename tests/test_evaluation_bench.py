"""Evaluation harness and the one-command benchmark."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

import bench.__main__ as bench_main
from coach_rag.embeddings import HashEmbedder
from coach_rag.evaluation import (
    Config,
    EvalError,
    default_configs,
    evaluate,
    load_questions,
    markdown_table,
    run_suite,
)

ROOT = Path(__file__).resolve().parent.parent


def _write(path: Path, rows: list[object]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    return path


def test_load_questions_validates(tmp_path):
    good = _write(tmp_path / "q.jsonl", [{"question": "x", "relevant": ["a"]}])
    assert load_questions(good) == [{"question": "x", "relevant": ["a"]}]
    with pytest.raises(EvalError, match="not found"):
        load_questions(tmp_path / "missing.jsonl")
    (tmp_path / "bad.jsonl").write_text("{oops\n")
    with pytest.raises(EvalError, match=":1: invalid JSON"):
        load_questions(tmp_path / "bad.jsonl")
    no_rel = _write(tmp_path / "norel.jsonl", [{"question": "x", "relevant": []}])
    with pytest.raises(EvalError, match="'relevant'"):
        load_questions(no_rel)


def test_evaluate_on_fixture(rag):
    questions = [
        {
            "question": "How did my long runs trend this month?",
            "relevant": ["workout:i2", "workout:i5"],
        },
        {"question": "Which shoes have the most km?", "relevant": ["shoe:g1"]},
    ]
    m = evaluate(rag, questions, Config("rr", "hybrid", rag.reranker))
    assert m["recall@5"] == 1.0 and m["mrr"] == 1.0 and m["ndcg@5"] == pytest.approx(1.0)
    assert m["latency_ms_p95"] >= 0
    with pytest.raises(EvalError):
        evaluate(rag, [], Config("x", "bm25"))


def test_run_suite_and_table(docs):
    questions = [{"question": "Which shoes have the most km?", "relevant": ["shoe:g1"]}]
    rows = run_suite(docs, questions, HashEmbedder(dim=64))
    assert [r["config"] for r in rows] == [c.label for c in default_configs()]
    table = markdown_table(rows)
    assert table.count("\n") == len(rows) + 1 and "hash-64" in table


def test_bench_offline_writes_results_and_chart(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench_main.ollama, "is_available", lambda *a, **k: False)
    before = {"coach_rag": {"rows": [{"embedder": "hash-512", "config": bench_main.HEADLINE,
                                      "recall@5": 0.8, "mrr": 0.9, "ndcg@5": 0.85}]}}  # fmt: skip
    (tmp_path / "before.json").write_text(json.dumps(before))
    out, chart = tmp_path / "results.json", tmp_path / "chart.png"
    code = bench_main.main(
        ["--out", str(out), "--chart", str(chart), "--before", str(tmp_path / "before.json")]
    )
    assert code == 0 and chart.stat().st_size > 1000
    result = json.loads(out.read_text())
    assert result["seed"] == bench_main.SEED and result["coach_rag"]["questions"] == 34
    assert {r["embedder"] for r in result["coach_rag"]["rows"]} == {"hash-512"}
    assert any("skipped" in note for note in result["skipped"])
    headline = next(r for r in result["coach_rag"]["rows"] if r["config"] == bench_main.HEADLINE)
    assert headline["recall@5"] >= 0.9 and headline["mrr"] >= 0.95  # regression guard
    assert "nDCG@5" in capsys.readouterr().out


def test_bench_is_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_main.ollama, "is_available", lambda *a, **k: False)
    runs = []
    for name in ("a", "b"):
        out = tmp_path / f"{name}.json"
        bench_main.main(["--embedders", "hash", "--out", str(out), "--no-chart"])
        rows = json.loads(out.read_text())["coach_rag"]["rows"]
        runs.append(
            [{k: v for k, v in r.items() if "latency" not in k and "_s" not in k} for r in rows]
        )
    assert runs[0] == runs[1]


def test_bench_ollama_only_when_unreachable(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_main.ollama, "is_available", lambda *a, **k: False)
    out = tmp_path / "r.json"
    bench_main.main(["--embedders", "ollama", "--out", str(out), "--no-chart"])
    assert json.loads(out.read_text())["coach_rag"]["rows"] == []


def test_bench_picks_ollama_when_available(monkeypatch):
    monkeypatch.setattr(bench_main.ollama, "is_available", lambda *a, **k: True)
    embedders, notes = bench_main._embedders("auto")
    assert [e.name for e in embedders] == ["hash-512", "ollama-nomic-embed-text"] and not notes


def test_package_main_runs_cli(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["coach_rag", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("coach_rag", run_name="__main__")
    assert exc.value.code == 0 and "ask" in capsys.readouterr().out
