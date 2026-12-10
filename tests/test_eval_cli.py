import math

import pytest

from coach_rag import cli
from coach_rag.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall_and_mrr():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"b", "z"}, 5) == 0.5
    assert recall_at_k(ranked, set(), 5) == 0.0
    assert reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"z"}) == 0.0


def test_ndcg():
    assert ndcg_at_k(["a", "b"], {"a"}, 10) == 1.0
    expected = (1 / math.log2(3)) / 1.0
    assert ndcg_at_k(["x", "a"], {"a"}, 10) == pytest.approx(expected)
    assert ndcg_at_k(["x"], {"a"}, 10) == 0.0


def test_pipeline_ask_returns_cited_answer(rag):
    ans = rag.ask("How did my long runs trend this month?", k=3)
    ids = [h.doc.id for h in ans.hits]
    assert set(ids) == {"workout:i2", "workout:i5"}  # October long run filtered out
    assert set(ans.citations) <= set(ids) and ans.citations


def test_cli_ask_offline(data_dir, tmp_path, capsys):
    code = cli.main(
        [
            "ask",
            "Which shoes have the most km?",
            "--data",
            str(data_dir),
            "--embedder",
            "hash",
            "--reranker",
            "heuristic",
            "--generator",
            "extractive",
            "--index-dir",
            str(tmp_path / "idx"),
            "--today",
            "2026-11-30",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "Sources:" in out and "[shoe:g1]" in out


def test_cli_missing_data_dir(tmp_path, capsys):
    code = cli.main(
        [
            "ask",
            "hi",
            "--data",
            str(tmp_path / "nope"),
            "--embedder",
            "hash",
            "--reranker",
            "none",
            "--generator",
            "extractive",
        ]
    )
    assert code == 2 and "not found" in capsys.readouterr().err


def test_cli_demo_on_synthetic(tmp_path, capsys):
    code = cli.main(
        [
            "demo",
            "--embedder",
            "hash",
            "--reranker",
            "heuristic",
            "--generator",
            "extractive",
            "--index-dir",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and out.count("Q: ") == len(cli.DEMO_QUESTIONS)
