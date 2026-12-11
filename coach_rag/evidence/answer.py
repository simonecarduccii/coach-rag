"""Answers with PMID citations and an automatic check that each cited sentence is supported.

1. A generator writes sentences ending with ``[PMID:12345678]`` citations.
2. Citations to PMIDs that were not in the context are removed (hallucinated ids).
3. A judge checks every cited sentence against the abstracts it cites:
   ``LLMSupportJudge`` (local LLM, yes/no log-odds) or ``LexicalSupportJudge`` (offline).
4. Unsupported sentences are flagged (default) or dropped.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from coach_rag import ollama
from coach_rag.evidence.corpus import Article
from coach_rag.evidence.search import EvidenceHit
from coach_rag.text import tokenize

_BRACKET = re.compile(r"\[([^\[\]]{1,200})\]")
_PMID = re.compile(r"(?:PMID\s*:?\s*)?(\d{5,9})", re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"])")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_SECTION = re.compile(r"\b[A-Z][A-Z ]{2,30}:\s")
# Words that carry no evidential content in a claim about a study.
_GENERIC = frozenset(
    tokenize(
        "study studies evidence suggest suggests suggested show shows showed shown found "
        "find finding findings report reports reported research trial trials result results "
        "may might can could also however overall indicate indicates indicated associated "
        "compared effect effects significant significantly improve improved improvement "
        "pmid athlete athletes runner runners individual"
    )
)


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, keeping a trailing citation with its sentence."""
    parts = [p.strip() for p in _SENT_SPLIT.split(text.strip()) if p.strip()]
    out: list[str] = []
    for p in parts:
        if out and p.startswith("[") and _BRACKET.match(p):
            m = _BRACKET.match(p)
            assert m is not None
            out[-1] = f"{out[-1]} {m.group(0)}"
            rest = p[m.end() :].strip()
            if rest:
                out.append(rest)
        else:
            out.append(p)
    return out


def cited_pmids(sentence: str) -> list[str]:
    """PMIDs cited in bracket groups like ``[PMID:1]`` or ``[PMID: 1, PMID: 2]``."""
    found: list[str] = []
    for group in _BRACKET.findall(sentence):
        if "pmid" not in group.lower() and not re.fullmatch(r"[\d,;\s]+", group):
            continue
        for pmid in _PMID.findall(group):
            if pmid not in found:
                found.append(pmid)
    return found


def strip_citations(sentence: str) -> str:
    """The claim without its citation brackets (what the judge must verify)."""
    return re.sub(
        r"\s+", " ", _BRACKET.sub(lambda m: "" if cited_pmids(m.group(0)) else m.group(0), sentence)
    ).strip()


@dataclass
class CitedSentence:
    """One sentence of the answer, the PMIDs it cites and the support verdict."""

    text: str
    pmids: list[str]
    supported: bool | None  # None = no citation, so nothing to check
    score: float | None = None
    invalid_pmids: list[str] = field(default_factory=list)


@dataclass
class EvidenceAnswer:
    """Final answer: text, sentence-level verdicts and the sources used."""

    text: str
    sentences: list[CitedSentence]
    hits: list[EvidenceHit]
    generator: str = ""
    judge: str = ""

    @property
    def cited(self) -> list[CitedSentence]:
        """Sentences carrying a citation (including ones whose ids were all invalid)."""
        return [s for s in self.sentences if s.pmids or s.invalid_pmids]

    @property
    def faithfulness(self) -> float | None:
        """Share of cited sentences that the judge finds supported (None if none cited)."""
        cited = self.cited
        if not cited:
            return None
        return sum(bool(s.supported) for s in cited) / len(cited)

    @property
    def citations(self) -> list[str]:
        seen: list[str] = []
        for s in self.sentences:
            seen.extend(p for p in s.pmids if p not in seen)
        return seen


class SupportJudge(Protocol):
    name: str

    def judge(self, claim: str, articles: Sequence[Article]) -> tuple[bool, float]: ...


class LexicalSupportJudge:
    """Offline proxy: the claim's content words and numbers must occur in the abstracts.

    Cheap and conservative on numbers (a number not in the abstract fails the claim); it
    cannot detect negation flips, which is why the LLM judge is the default.
    """

    name = "lexical"

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def judge(self, claim: str, articles: Sequence[Article]) -> tuple[bool, float]:
        source = " ".join(f"{a.title} {a.abstract}" for a in articles)
        vocab = set(tokenize(source))
        words = [t for t in tokenize(claim) if t not in _GENERIC and not t.isdigit()]
        coverage = sum(t in vocab for t in words) / len(words) if words else 0.0
        numbers_ok = all(n in source for n in _NUMBER.findall(claim))
        return coverage >= self.threshold and numbers_ok, coverage


JUDGE_PROMPT = """Abstract(s):
{abstracts}

Claim: {claim}

Is every part of the claim stated in or directly implied by the abstract(s) above \
(same direction of effect, same population, same numbers)? Answer yes or no."""


class LLMSupportJudge:
    """Local LLM entailment check: log P(yes) - log P(no) > ``threshold`` means supported."""

    def __init__(
        self,
        model: str = ollama.LLM_MODEL,
        threshold: float = 0.0,
        score_fn: Callable[[str], float] | None = None,
    ) -> None:
        self.model, self.threshold = model, threshold
        self._score = score_fn or (lambda p: ollama.yes_no_logit(p, model=self.model))
        self.name = f"llm-{model}"

    def judge(self, claim: str, articles: Sequence[Article]) -> tuple[bool, float]:
        abstracts = "\n\n".join(f"[PMID:{a.pmid}] {a.title}\n{a.abstract[:3000]}" for a in articles)
        logit = self._score(JUDGE_PROMPT.format(abstracts=abstracts, claim=claim))
        return logit > self.threshold, logit


def verify(
    text: str,
    hits: Sequence[EvidenceHit],
    judge: SupportJudge,
    drop_unsupported: bool = False,
) -> tuple[str, list[CitedSentence]]:
    """Check every cited sentence; return the (possibly pruned) text and the verdicts."""
    context = {h.article.pmid: h.article for h in hits}
    sentences: list[CitedSentence] = []
    kept: list[str] = []
    for sent in split_sentences(text):
        pmids = cited_pmids(sent)
        valid = [p for p in pmids if p in context]
        invalid = [p for p in pmids if p not in context]
        clean = sent
        for p in invalid:  # drop hallucinated ids from the text
            clean = re.sub(rf"(?:PMID\s*:?\s*)?{p}\s*[,;]?\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\[\s*[,;]?\s*\]", "", clean).strip()
        if not pmids:
            sentences.append(CitedSentence(clean, [], None))
            kept.append(clean)
            continue
        if not valid:
            sentences.append(CitedSentence(clean, [], False, 0.0, invalid))
            if not drop_unsupported:
                kept.append(clean)
            continue
        ok, score = judge.judge(strip_citations(clean), [context[p] for p in valid])
        sentences.append(CitedSentence(clean, valid, ok, score, invalid))
        if ok or not drop_unsupported:
            kept.append(clean)
    return " ".join(kept), sentences


class Generator(Protocol):
    name: str

    def write(self, question: str, hits: Sequence[EvidenceHit], athlete: str) -> str: ...


ANSWER_PROMPT = """You are an evidence-based assistant for an endurance-running coach.

Studies (each starts with its PMID, year and study type):
{context}

Athlete context (made available by the coach; may be empty):
{athlete}

Question: {question}

Rules:
- Use ONLY the studies above. If they do not answer the question, say so.
- Write 3 to 6 short sentences. Every sentence that reports a finding must end with the
  PMIDs it is based on, copied exactly, e.g. [PMID:12345678] or [PMID:12345678, PMID:23456789].
- Only cite a study for what its abstract actually reports; keep numbers exact.
- Prefer meta-analyses, systematic reviews and randomised trials; say when evidence is weak.
- If an athlete context is given, end with ONE sentence starting "For this athlete:" that
  applies the evidence to it, without a citation.

Answer:"""


def format_context(hits: Sequence[EvidenceHit], max_chars: int = 1200) -> str:
    rows = []
    for h in hits:
        a = h.article
        rows.append(
            f"[PMID:{a.pmid}] ({a.year or 'n.d.'}, {a.study_type}) {a.title}\n"
            f"{a.abstract[:max_chars]}"
        )
    return "\n\n".join(rows)


class LLMGenerator:
    """Grounded answer from a local LLM (qwen3:8b, thinking off)."""

    def __init__(
        self,
        model: str = ollama.LLM_MODEL,
        max_context: int = 6,
        complete: Callable[[str], str] | None = None,
    ) -> None:
        self.model, self.max_context = model, max_context
        self._complete = complete or (
            lambda p: ollama.generate(p, model=self.model, max_tokens=450)
        )
        self.name = f"llm-{model}"

    def write(self, question: str, hits: Sequence[EvidenceHit], athlete: str) -> str:
        prompt = ANSWER_PROMPT.format(
            context=format_context(hits[: self.max_context]) or "(no studies found)",
            athlete=athlete or "(none)",
            question=question,
        )
        return self._complete(prompt).strip()


def conclusion(article: Article) -> str:
    """The abstract's conclusion section, else its last sentence."""
    m = re.search(r"CONCLUSIONS?:\s*(.+)$", article.abstract)
    if m:
        return _SECTION.split(m.group(1))[0].strip()
    sents = split_sentences(article.abstract)
    return sents[-1] if sents else article.title


class ExtractiveGenerator:
    """Offline answer: the conclusion of each top study, quoted and cited."""

    name = "extractive"

    def __init__(self, max_items: int = 4) -> None:
        self.max_items = max_items

    def write(self, question: str, hits: Sequence[EvidenceHit], athlete: str) -> str:
        if not hits:
            return "No study in the corpus matches this question."
        out = []
        for h in hits[: self.max_items]:
            text = conclusion(h.article).rstrip(".")
            out.append(f"{text} [PMID:{h.article.pmid}].")
        return " ".join(out)


def make_generator(kind: str = "auto") -> Generator:
    """``extractive``, ``llm`` or ``auto`` (LLM if Ollama has the model)."""
    if kind == "llm" or (kind == "auto" and ollama.is_available(ollama.LLM_MODEL)):
        return LLMGenerator()
    return ExtractiveGenerator()


def make_judge(kind: str = "auto") -> SupportJudge:
    """``lexical``, ``llm`` or ``auto`` (LLM if Ollama has the model)."""
    if kind == "llm" or (kind == "auto" and ollama.is_available(ollama.LLM_MODEL)):
        return LLMSupportJudge()
    return LexicalSupportJudge()
