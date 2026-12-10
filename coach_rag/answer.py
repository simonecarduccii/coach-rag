"""Answer generation with document-id citations, plus citation validation."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from coach_rag import ollama
from coach_rag.query import ParsedQuery
from coach_rag.retrieval import Hit

CITATION = re.compile(r"\[((?:workout|wellness|shoe|goal|note):[A-Za-z0-9_.\-]+)\]")


@dataclass
class Answer:
    """Generated text plus the ids it cites (all guaranteed to be in the context)."""

    text: str
    citations: list[str]
    hits: list[Hit] = field(default_factory=list)


def extract_citations(text: str, allowed: set[str]) -> tuple[list[str], list[str]]:
    """Return (valid, invalid) cited ids in order of first appearance."""
    valid: list[str] = []
    invalid: list[str] = []
    for cid in CITATION.findall(text):
        bucket = valid if cid in allowed else invalid
        if cid not in bucket:
            bucket.append(cid)
    return valid, invalid


def strip_invalid(text: str, invalid: list[str]) -> str:
    """Remove citations that do not point at a retrieved document (hallucinated ids)."""
    for cid in invalid:
        text = text.replace(f"[{cid}]", "")
    return text


class Generator(Protocol):
    """Writes an answer from the question and the retrieved context."""

    name: str

    def generate(self, query: ParsedQuery, hits: list[Hit]) -> Answer: ...


class ExtractiveGenerator:
    """Offline generator: lists the most relevant records verbatim, each with its citation."""

    name = "extractive"

    def __init__(self, max_items: int = 5) -> None:
        self.max_items = max_items

    def generate(self, query: ParsedQuery, hits: list[Hit]) -> Answer:
        top = hits[: self.max_items]
        if not top:
            return Answer("I found no matching records in your training history.", [], hits)
        if "shoe" in query.intents and any(h.doc.kind == "shoe" for h in top):
            shoes = sorted(
                (h for h in top if h.doc.kind == "shoe"),
                key=lambda h: -h.doc.metadata.get("distance_km", 0),
            )
            best = shoes[0].doc
            lead = (
                f"Highest mileage among retrieved shoes: {best.metadata['name']} with "
                f"{best.metadata['distance_km']:.0f} km [{best.id}]."
            )
        else:
            lead = f'Most relevant records for: "{query.text}"'
        # Chronological order makes trends readable; undated records (shoes, goals) first.
        ordered = sorted(top, key=lambda h: (h.doc.date is not None, h.doc.date or 0))
        lines = [lead] + [f"- {h.doc.text} [{h.doc.id}]" for h in ordered]
        text = "\n".join(lines)
        return Answer(text, extract_citations(text, {h.doc.id for h in hits})[0], hits)


ANSWER_PROMPT = """You are a careful running coach. Today is {today}.

Training records (each line starts with its id in square brackets):
{context}

Question: {question}

Rules:
- Use ONLY the records above; if they are not enough, say so.
- Max 6 sentences, with concrete numbers.
- After EVERY sentence that uses a record, write its id in square brackets, copied exactly.
  Example: "HRV was 64.3 ms on Monday [wellness:2026-11-30]."

Answer:"""


class LLMGenerator:
    """Grounded generation with a local Ollama model; invalid citations are removed."""

    def __init__(
        self,
        model: str = ollama.LLM_MODEL,
        max_context: int = 8,
        complete: Callable[[str], str] | None = None,
    ) -> None:
        self.model, self.max_context = model, max_context
        self.name = f"llm-{model}"
        self._complete = complete or (
            lambda p: ollama.generate(p, model=self.model, max_tokens=400)
        )

    def generate(self, query: ParsedQuery, hits: list[Hit]) -> Answer:
        context_hits = hits[: self.max_context]
        context = "\n".join(f"[{h.doc.id}] {h.doc.text}" for h in context_hits)
        raw = self._complete(
            ANSWER_PROMPT.format(
                today=query.today.isoformat(),
                context=context or "(no records)",
                question=query.text,
            )
        )
        valid, invalid = extract_citations(raw, {h.doc.id for h in context_hits})
        text = strip_invalid(raw, invalid).strip()
        if not valid and context_hits:  # never return an unsupported answer silently
            text += "\n(No valid citations in the model output; see sources below.)"
        return Answer(text, valid, hits)


def make_generator(kind: str = "auto") -> Generator:
    """Factory: ``extractive``, ``llm`` or ``auto`` (LLM if available)."""
    if kind == "llm" or (kind == "auto" and ollama.is_available(ollama.LLM_MODEL)):
        return LLMGenerator()
    return ExtractiveGenerator()
