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


# v2. The first version ("Is every part of the claim stated in or directly implied by the
# abstract(s) ... (same direction of effect, same population, same numbers)?") was
# miscalibrated: near-verbatim claims scored log-odds around -1 to -3, below the 0 threshold.
# See judge_calibration() in evaluate.py for the check that guards this prompt.
JUDGE_PROMPT = """Abstract:
{abstracts}

Claim: {claim}

Does the abstract support the claim? Answer yes or no."""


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
        abstracts = "\n\n".join(f"[PMID:{a.pmid}] {a.title}\n{a.abstract[:6000]}" for a in articles)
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
        clean = _citations_last(re.sub(r"\[\s*[,;]?\s*\]", "", clean).strip())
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

    def write(
        self, question: str, hits: Sequence[EvidenceHit], athlete: str, form: str = "answer"
    ) -> str: ...


# form="decision": the coach answers the athlete's question first, then gives the reasons.
DECISION_RULES = """- Start with ONE line that answers the question, then a line break:
  "Decision: Yes: <what to do>." or "Decision: No: <what to do instead>." or
  "Decision: Yes, but reduced: <how much>." After the colon give concrete amounts (km,
  minutes, intensity, days) based on the athlete context. No ids on this line.
  Weigh the athlete's signals (fatigue, HRV, recovery, races) and the evidence; when
  signals point to poor recovery, do not answer a plain "Yes".
- Then the reasons, following the rules below.
"""

DECISION_LABELS = {"yes": "Yes", "no": "No", "reduced": "Yes, but reduced"}
DECISION_LABELS_IT = {"yes": "Sì", "no": "No", "reduced": "Sì, ma ridotto"}
_DECISION = re.compile(
    r"^\W*decision\W*:?\s*(yes,?\s*but\s*reduced|yes|no)\b[\s.,:;\-\u2014]*(.*)$",
    re.IGNORECASE,
)


@dataclass
class Decision:
    label: str  # yes | no | reduced | unclear
    detail: str = ""  # what to do, e.g. "20 km easy instead of 30 km"

    @property
    def text(self) -> str:
        if self.label == "unclear":
            return "Decision: unclear."
        head = f"Decision: {DECISION_LABELS[self.label]}"
        return f"{head}: {self.detail}." if self.detail else f"{head}."


def parse_decision(draft: str) -> tuple[Decision, str]:
    """Split a decision-form draft into its decision line and the reasons that follow."""
    lines = draft.strip().splitlines()
    for i, line in enumerate(lines[:3]):
        m = _DECISION.match(line.strip())
        if not m:
            continue
        word = re.sub(r"\W+", " ", m.group(1).lower()).strip()
        label = "reduced" if "reduced" in word else word
        detail = m.group(2).strip()
        rest = lines[i + 1 :]
        if cited_pmids(detail):  # the model ran the reasons onto the decision line
            first, _, tail = detail.partition(". ")
            detail, rest = first, [tail, *rest]
        detail = detail.rstrip(".").strip()
        return Decision(label, detail), "\n".join(rest).strip()
    return Decision("unclear"), draft.strip()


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

    def write(
        self, question: str, hits: Sequence[EvidenceHit], athlete: str, form: str = "answer"
    ) -> str:
        prompt = ANSWER_PROMPT.format(
            context=format_context(hits[: self.max_context]) or "(no studies found)",
            athlete=athlete or "(none)",
            question=question,
        )
        if form == "decision":
            prompt = prompt.replace("Rules:\n", "Rules:\n" + DECISION_RULES, 1)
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

    def write(
        self, question: str, hits: Sequence[EvidenceHit], athlete: str, form: str = "answer"
    ) -> str:
        if not hits:
            return "No study in the corpus matches this question."
        out = []
        for h in hits[: self.max_items]:
            text = conclusion(h.article).rstrip(".")
            out.append(f"{text} [PMID:{h.article.pmid}].")
        return " ".join(out)


_LABEL = re.compile(r"(?:^|\s)([A-Z][A-Z ,&/()-]{2,40}):\s")
_LOW_VALUE = (
    "BACKGROUND",
    "INTRODUCTION",
    "METHOD",
    "DESIGN",
    "SETTING",
    "PARTICIPANT",
    "DATA SOURCE",
    "STUDY SELECTION",
    "ELIGIBILITY",
    "SEARCH",
    "PURPOSE",
    "OBJECTIVE",
    "AIM",
    "CONTEXT",
    "REGISTRATION",
    "TRIAL REGISTRATION",
    "LEVEL OF EVIDENCE",
)
_HIGH_VALUE = ("RESULT", "FINDING", "CONCLUSION", "INTERPRETATION", "MAIN OUTCOME")


@dataclass
class EvidenceSentence:
    """A sentence lifted from an abstract, with where it came from."""

    eid: str
    pmid: str
    text: str
    section: str
    score: float


def abstract_sentences(article: Article) -> list[tuple[str, str]]:
    """(section label, sentence) pairs; unlabelled abstracts get label ``""``."""
    text = article.abstract
    marks = list(_LABEL.finditer(text))
    if not marks:
        return [("", s) for s in split_sentences(text)]
    out: list[tuple[str, str]] = []
    if marks[0].start() > 0:
        out += [("", s) for s in split_sentences(text[: marks[0].start()])]
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out += [(m.group(1).strip(), s) for s in split_sentences(text[m.end() : end])]
    return out


def select_evidence(
    question: str,
    hits: Sequence[EvidenceHit],
    per_study: int = 2,
    max_items: int = 8,
) -> list[EvidenceSentence]:
    """Pick the abstract sentences most worth quoting: results/conclusions, question overlap."""
    q = set(tokenize(question))
    chosen: list[EvidenceSentence] = []
    for h in hits:
        sents = abstract_sentences(h.article)
        scored = []
        for pos, (label, sent) in enumerate(sents):
            if len(sent) < 30:
                continue
            words = set(tokenize(sent))
            score = len(q & words) / (1 + len(words)) ** 0.5
            up = label.upper()
            if any(k in up for k in _HIGH_VALUE):
                score += 1.0
            elif any(k in up for k in _LOW_VALUE):
                score -= 1.0
            elif not label and pos >= len(sents) - 3:  # unlabelled: findings come last
                score += 0.5
            scored.append((score, pos, label, sent))
        best = sorted(scored, key=lambda x: (-x[0], x[1]))[:per_study]
        for score, _, label, sent in sorted(best, key=lambda x: x[1]):
            chosen.append(EvidenceSentence("", h.article.pmid, sent, label, score))
    chosen = chosen[:max_items]
    for i, ev in enumerate(chosen, 1):
        ev.eid = f"E{i}"
    return chosen


GROUNDED_PROMPT = """You help an endurance-running coach. Below are sentences quoted verbatim
from study abstracts, each with an id.

Evidence:
{evidence}

Athlete context (may be empty):
{athlete}

Question: {question}

Write the answer in English, 3 to 6 short sentences.
- Each sentence states what one or two evidence sentences report, staying as close to their
  wording as possible: no facts, numbers, durations, populations or advice that are not in
  them. End it with their ids, e.g. [E2] or [E1, E4].
- These sentences describe the studies only: never mention the athlete in them.
- If the evidence does not answer the question, say so in one sentence without ids.
- If an athlete context is given, end with ONE sentence that starts "For this athlete:" and
  applies the evidence to it, without ids.

Answer:"""

TRANSLATE_PROMPT = """Translate each numbered sentence into {language}. Keep every \
[PMID:...] citation exactly as it is, keep numbers unchanged, add nothing. Reply with the \
same numbering, one sentence per line, nothing else.

{sentences}"""

_EID = re.compile(r"\[\s*(E\d+(?:\s*[,;]\s*E\d+)*)\s*\]")
_ITALIAN = frozenset(
    {"il", "lo", "la", "gli", "le", "di", "del", "della", "che", "non", "con", "per", "sono"}
    | {"mio", "mia", "faccio", "è"}
)


def question_language(question: str) -> str:
    """``"Italian"`` or ``"English"`` (simple function-word test; enough for the coach)."""
    words = set(re.findall(r"[a-zà-ù]+", question.lower()))
    return "Italian" if len(words & _ITALIAN) >= 2 else "English"


_LEADING_CITE = re.compile(r"^((?:\[[^\]]*PMID[^\]]*\]\s*)+)(.+)$")


def _citations_last(sentence: str) -> str:
    """Translators sometimes move ``[PMID:x]`` to the front: put it back at the end."""
    m = _LEADING_CITE.match(sentence)
    if not m:
        return sentence
    body, cites = m.group(2).strip(), m.group(1).strip()
    end = body[-1] if body[-1] in ".!?" else ""
    return f"{body.rstrip('.!?')} {cites}{end or '.'}"


def _translate_batch(
    sentences: Sequence[str], language: str, complete: Callable[[str], str]
) -> list[str] | None:
    """One numbered call; ``None`` if the reply does not match line for line."""
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(sentences, 1))
    try:
        raw = complete(TRANSLATE_PROMPT.format(language=language, sentences=numbered))
    except ollama.OllamaError:
        return None
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    out = [_citations_last(re.sub(r"^\d+[.)]\s*", "", ln)) for ln in lines]
    if len(out) != len(sentences) or any(
        cited_pmids(o) != cited_pmids(t) for o, t in zip(out, sentences, strict=True)
    ):
        return None
    return out


def translate_sentences(
    sentences: Sequence[str], language: str, complete: Callable[[str], str]
) -> list[str]:
    """Translate verified sentences one-to-one.

    A batch whose reply does not match line for line (or loses a citation) is retried one
    sentence at a time; a sentence that still fails stays in English rather than risk a
    changed claim.
    """
    if not sentences or language == "English":
        return list(sentences)
    batch = _translate_batch(sentences, language, complete)
    if batch is not None:
        return batch
    return [(_translate_batch([t], language, complete) or [t])[0] for t in sentences]


class GroundedGenerator:
    """Extract-then-rephrase: quote abstract sentences, let the LLM restate only those.

    Every output sentence cites evidence ids ``[E3]`` that are mapped back to PMIDs, so a
    claim can only point at the sentences it was built from; ``verify`` then drops what the
    judge still finds unsupported.
    """

    def __init__(
        self,
        model: str = ollama.LLM_MODEL,
        max_context: int = 6,
        per_study: int = 2,
        max_items: int = 8,
        complete: Callable[[str], str] | None = None,
    ) -> None:
        self.model, self.max_context = model, max_context
        self.per_study, self.max_items = per_study, max_items
        self._complete = complete or (
            lambda p: ollama.generate(p, model=self.model, max_tokens=450)
        )
        self.name = f"grounded-{model}"
        self.last_evidence: list[EvidenceSentence] = []

    def write(
        self, question: str, hits: Sequence[EvidenceHit], athlete: str, form: str = "answer"
    ) -> str:
        evidence = select_evidence(
            question, hits[: self.max_context], self.per_study, self.max_items
        )
        self.last_evidence = evidence
        if not evidence:
            return "No study in the corpus matches this question."
        years = {h.article.pmid: h.article for h in hits}
        block = "\n".join(
            f"[{e.eid}] ({years[e.pmid].year or 'n.d.'}, {years[e.pmid].study_type}) {e.text}"
            for e in evidence
        )
        prompt = GROUNDED_PROMPT.format(
            evidence=block, athlete=athlete or "(none)", question=question
        )
        if form == "decision":
            prompt = prompt.replace("6 short sentences.\n", "6 short sentences.\n" + DECISION_RULES)
        raw = self._complete(prompt).strip()
        return map_evidence_ids(raw, evidence)


_LEADING_IDS = re.compile(
    r"(^|(?<=[.!?]\s))(\[\s*E\d+(?:\s*[,;]\s*E\d+)*\s*\])\s+([A-Za-z][^\[\]\n]*?)([.!?])(?=\s|$)",
    re.MULTILINE,
)


def map_evidence_ids(text: str, evidence: Sequence[EvidenceSentence]) -> str:
    """Replace ``[E1, E3]`` with ``[PMID:a, PMID:b]``; unknown ids are dropped.

    The model sometimes writes the ids before its sentence (``[E2] Tapers help.``): they
    are moved to the end first, so each sentence keeps its own citation.
    """
    by_id = {e.eid: e.pmid for e in evidence}
    text = _LEADING_IDS.sub(r"\3 \2\4", text)

    def repl(m: re.Match[str]) -> str:
        pmids: list[str] = []
        for eid in re.findall(r"E\d+", m.group(1)):
            p = by_id.get(eid)
            if p and p not in pmids:
                pmids.append(p)
        return "[" + ", ".join(f"PMID:{p}" for p in pmids) + "]" if pmids else ""

    return re.sub(r"\s+([.!?])", r"\1", _EID.sub(repl, text))


def make_generator(kind: str = "auto") -> Generator:
    """``grounded``, ``llm``, ``extractive`` or ``auto`` (grounded if Ollama has the model)."""
    if kind == "llm":
        return LLMGenerator()
    if kind == "grounded" or (kind == "auto" and ollama.is_available(ollama.LLM_MODEL)):
        return GroundedGenerator()
    return ExtractiveGenerator()


def make_judge(kind: str = "auto") -> SupportJudge:
    """``lexical``, ``llm`` or ``auto`` (LLM if Ollama has the model)."""
    if kind == "llm" or (kind == "auto" and ollama.is_available(ollama.LLM_MODEL)):
        return LLMSupportJudge()
    return LexicalSupportJudge()
