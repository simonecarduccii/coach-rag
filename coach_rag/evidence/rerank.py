"""Second-stage re-ranking of the first-stage candidates.

``LLMReranker`` asks a local LLM (qwen3:8b, thinking off) one yes/no question per
candidate and reads log P(yes) - log P(no) from the first token, a graded relevance score
(pointwise, monoT5-style). The final score mixes it with the first-stage rank:

    score = llm_logit + weight * -log(first_stage_rank)

``weight`` and the re-ranking depth are chosen on the dev split only.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from coach_rag import ollama
from coach_rag.evidence.search import EvidenceHit

RERANK_PROMPT = """You judge scientific evidence for an endurance-running coach.

Question: {question}

Study
Title: {title}
Abstract: {abstract}

Does this study directly investigate the question (same intervention or exposure, \
outcome and kind of population)? Answer yes or no."""


class Reranker(Protocol):
    name: str

    def rerank(self, question: str, hits: list[EvidenceHit]) -> list[EvidenceHit]: ...


class ScoreCache:
    """Thread-safe JSON cache of LLM scores, so re-runs and ablations are free."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.data: dict[str, float] = {}
        if self.path and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except (OSError, ValueError):
                self.data = {}

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()

    def get(self, key: str) -> float | None:
        with self._lock:
            return self.data.get(key)

    def put(self, key: str, value: float) -> None:
        with self._lock:
            self.data[key] = value

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            tmp.replace(self.path)


class LLMReranker:
    """Pointwise yes/no relevance with a local LLM, parallel requests, cached scores."""

    def __init__(
        self,
        model: str = ollama.LLM_MODEL,
        depth: int = 30,
        weight: float = 1.0,
        workers: int = 4,
        cache: ScoreCache | None = None,
        score_fn: Callable[[str], float] | None = None,
        max_abstract_chars: int = 1500,
    ) -> None:
        self.model, self.depth, self.weight, self.workers = model, depth, weight, workers
        self.cache = cache or ScoreCache(None)
        self.max_abstract_chars = max_abstract_chars
        self._score = score_fn or (lambda prompt: ollama.yes_no_logit(prompt, model=self.model))
        self.name = f"llm-{model}"

    def llm_score(self, question: str, hit: EvidenceHit) -> float:
        a = hit.article
        key = ScoreCache.key(self.model, RERANK_PROMPT, question, a.pmid)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        prompt = RERANK_PROMPT.format(
            question=question, title=a.title, abstract=a.abstract[: self.max_abstract_chars]
        )
        value = self._score(prompt)
        self.cache.put(key, value)
        return value

    def rerank(self, question: str, hits: list[EvidenceHit]) -> list[EvidenceHit]:
        head, tail = hits[: self.depth], hits[self.depth :]
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            logits = list(pool.map(lambda h: self.llm_score(question, h), head))
        self.cache.save()  # scores are expensive: keep them even if the run is interrupted
        rescored = []
        for rank, (hit, logit) in enumerate(zip(head, logits, strict=True), start=1):
            score = logit - self.weight * math.log(rank)
            stages = hit.stages | {"llm": logit, "first_rank": float(rank)}
            rescored.append(EvidenceHit(hit.article, score, stages))
        rescored.sort(key=lambda h: (-h.score, h.stages["first_rank"]))
        return rescored + tail


def make_reranker(
    kind: str, cache_dir: str | Path | None = None, depth: int = 30, weight: float = 1.0
) -> Reranker | None:
    """``none``, ``llm`` or ``auto`` (LLM if Ollama has the model)."""
    if kind == "none":
        return None
    if kind == "llm" or (kind == "auto" and ollama.is_available(ollama.LLM_MODEL)):
        cache = ScoreCache(Path(cache_dir) / "rerank_cache.json" if cache_dir else None)
        return LLMReranker(depth=depth, weight=weight, cache=cache)
    return None
