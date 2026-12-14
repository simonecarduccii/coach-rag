"""Ollama client, embedder and model-backed factories, with the HTTP layer faked."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import date
from typing import Any

import numpy as np
import pytest

from coach_rag import answer, cli, embeddings, ollama, rerank
from coach_rag.embeddings import HashEmbedder, OllamaEmbedder, make_embedder
from coach_rag.query import parse_query


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _fake_urlopen(body: Any, capture: list[Any] | None = None):
    def urlopen(req: Any, timeout: float = 0) -> _Resp:
        if capture is not None:
            capture.append(req)
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        return _Resp(raw)

    return urlopen


def _raise(exc: Exception):
    def urlopen(*_: Any, **__: Any) -> _Resp:
        raise exc

    return urlopen


def test_post_json_success_sends_json(monkeypatch):
    sent: list[Any] = []
    monkeypatch.setattr(ollama.urllib.request, "urlopen", _fake_urlopen({"ok": 1}, sent))
    assert ollama.post_json("/api/x", {"a": 1}, "http://h:1/") == {"ok": 1}
    assert sent[0].full_url == "http://h:1/api/x" and json.loads(sent[0].data) == {"a": 1}


@pytest.mark.parametrize(
    ("urlopen", "message"),
    [
        (_raise(urllib.error.URLError("refused")), "ollama serve"),
        (_raise(TimeoutError("slow")), "ollama serve"),
        (_fake_urlopen(b"not json"), "invalid JSON"),
        (_fake_urlopen([1, 2]), "expected an object"),
        (_fake_urlopen({"error": "model not found"}), "model not found"),
    ],
)
def test_post_json_errors_are_specific(monkeypatch, urlopen, message):
    monkeypatch.setattr(ollama.urllib.request, "urlopen", urlopen)
    with pytest.raises(ollama.OllamaError, match=message):
        ollama.post_json("/api/x", {})


def test_is_available(monkeypatch):
    tags = {"models": [{"name": "nomic-embed-text:latest"}, {"name": "qwen3:8b"}]}
    monkeypatch.setattr(ollama.urllib.request, "urlopen", _fake_urlopen(tags))
    assert ollama.is_available()
    assert ollama.is_available("nomic-embed-text") and ollama.is_available("qwen3:8b")
    assert not ollama.is_available("llama3")
    monkeypatch.setattr(ollama.urllib.request, "urlopen", _raise(urllib.error.URLError("x")))
    assert not ollama.is_available()
    monkeypatch.setattr(ollama.urllib.request, "urlopen", _fake_urlopen([1]))
    assert not ollama.is_available()


def test_generate_is_deterministic_request(monkeypatch):
    sent: list[Any] = []
    monkeypatch.setattr(ollama.urllib.request, "urlopen", _fake_urlopen({"response": "7"}, sent))
    assert ollama.generate("q", model="m", max_tokens=3) == "7"
    payload = json.loads(sent[0].data)
    assert payload["options"] == {
        "temperature": 0,
        "num_predict": 3,
        "seed": 0,
        "num_ctx": ollama.NUM_CTX,
    }
    assert payload["stream"] is False


def test_ollama_embedder_batches_and_prefixes(monkeypatch):
    calls: list[dict[str, Any]] = []

    def fake_post(path: str, payload: dict[str, Any], base_url: str) -> dict[str, Any]:
        calls.append(payload)
        return {"embeddings": [[3.0, 4.0] for _ in payload["input"]]}

    monkeypatch.setattr(embeddings.ollama, "post_json", fake_post)
    emb = OllamaEmbedder(batch_size=2)
    m = emb.embed_documents(["a", "b", "c"])
    assert m.shape == (3, 2) and np.allclose(m[0], [0.6, 0.8])
    assert [len(c["input"]) for c in calls] == [2, 1]
    assert calls[0]["input"][0] == "search_document: a"
    q = emb.embed_query("hi")
    assert q.shape == (2,) and calls[-1]["input"] == ["search_query: hi"]


def test_ollama_embedder_rejects_bad_response(monkeypatch):
    monkeypatch.setattr(embeddings.ollama, "post_json", lambda *a, **k: {"embeddings": []})
    with pytest.raises(ollama.OllamaError, match="embeddings"):
        OllamaEmbedder().embed_documents(["a"])


@pytest.mark.parametrize("up", [True, False])
def test_factories_follow_availability(monkeypatch, up):
    for mod in (embeddings, rerank, answer):
        monkeypatch.setattr(mod.ollama, "is_available", lambda *a, **k: up)
    assert isinstance(make_embedder("auto"), OllamaEmbedder if up else HashEmbedder)
    assert isinstance(make_embedder("hash"), HashEmbedder)
    assert isinstance(make_embedder("ollama"), OllamaEmbedder)
    assert isinstance(
        rerank.make_reranker("auto"), rerank.LLMReranker if up else rerank.HeuristicReranker
    )
    assert rerank.make_reranker("none") is None
    assert isinstance(rerank.make_reranker("heuristic"), rerank.HeuristicReranker)
    gen = answer.make_generator("auto")
    assert isinstance(gen, answer.LLMGenerator if up else answer.ExtractiveGenerator)


def test_cli_reports_ollama_failure(data_dir, tmp_path, monkeypatch, capsys):
    def down(*_: Any, **__: Any) -> dict[str, Any]:
        raise ollama.OllamaError("Ollama request failed: refused")

    monkeypatch.setattr(embeddings.ollama, "post_json", down)
    code = cli.main(
        ["ask", "hi", "--data", str(data_dir), "--embedder", "ollama", "--reranker", "none",
         "--generator", "extractive", "--index-dir", str(tmp_path / "i")]
    )  # fmt: skip
    assert code == 3 and "refused" in capsys.readouterr().err


def test_llm_reranker_and_generator_default_to_ollama(monkeypatch, docs):
    prompts: list[str] = []

    def fake_generate(prompt: str, model: str, max_tokens: int) -> str:
        prompts.append(prompt)
        return "8" if max_tokens == 4 else "Long run [workout:i5]."

    monkeypatch.setattr(rerank.ollama, "generate", fake_generate)
    q = parse_query("long run", date(2026, 11, 30))
    from coach_rag.retrieval import Hit

    hits = [Hit(d, 1.0) for d in docs if d.kind == "workout"]
    assert len(rerank.LLMReranker(top_n=2).rerank(q, hits)) == len(hits)
    ans = answer.LLMGenerator().generate(q, hits)
    assert ans.citations == ["workout:i5"] and len(prompts) == 3


def test_llm_generator_flags_answers_without_citations(docs):
    from coach_rag.retrieval import Hit

    q = parse_query("long run", date(2026, 11, 30))
    hits = [Hit(docs[0], 1.0)]
    ans = answer.LLMGenerator(complete=lambda p: "No ids here.").generate(q, hits)
    assert ans.citations == [] and "No valid citations" in ans.text


@pytest.mark.ollama
def test_real_nomic_embeddings_rank_related_text_higher():
    """Integration test against a real local Ollama (skipped when unreachable, e.g. in CI)."""
    emb = OllamaEmbedder()
    try:
        docs = emb.embed_documents(["hours of sleep and HRV", "carbon racing shoes mileage"])
        query = emb.embed_query("how did I sleep?")
    except ollama.OllamaError as exc:  # reachable but overloaded: environment, not a bug
        pytest.skip(f"Ollama did not answer: {exc}")
    assert query @ docs[0] > query @ docs[1]
