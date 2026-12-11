"""Article model, study-type classification and JSONL storage of the corpus."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Most to least specific; the first PubMed publication type that matches wins.
STUDY_TYPES = (
    "meta_analysis",
    "systematic_review",
    "guideline",
    "rct",
    "clinical_trial",
    "observational",
    "case_report",
    "review",
    "other",
)
_PUB_TYPE_MAP = {
    "meta_analysis": ("meta-analysis", "network meta-analysis"),
    "systematic_review": ("systematic review",),
    "guideline": ("guideline", "practice guideline", "consensus development conference"),
    "rct": ("randomized controlled trial", "equivalence trial", "pragmatic clinical trial"),
    "clinical_trial": (
        "clinical trial",
        "controlled clinical trial",
        "clinical trial, phase i",
        "clinical trial, phase ii",
        "clinical trial, phase iii",
        "clinical trial, phase iv",
    ),
    "observational": (
        "observational study",
        "multicenter study",
        "comparative study",
        "validation study",
        "evaluation study",
        "twin study",
    ),
    "case_report": ("case reports",),
    "review": ("review", "scoping review", "narrative review"),
}
# Publication types that are not studies at all: never used as gold evidence.
NON_STUDY = frozenset(
    {"editorial", "comment", "letter", "news", "published erratum", "retraction of publication"}
)
SECONDARY = frozenset({"meta_analysis", "systematic_review", "review", "guideline"})


def classify_study(pub_types: Sequence[str]) -> str:
    """Map PubMed publication types to one coarse study type (see ``STUDY_TYPES``)."""
    lowered = {p.strip().lower() for p in pub_types}
    for study_type in STUDY_TYPES[:-1]:
        if lowered & set(_PUB_TYPE_MAP[study_type]):
            return study_type
    return "other"


@dataclass
class Article:
    """One PubMed record: what we index, filter on and cite."""

    pmid: str
    title: str
    abstract: str
    year: int | None = None
    journal: str = ""
    pub_types: list[str] = field(default_factory=list)
    mesh: list[str] = field(default_factory=list)
    doi: str = ""
    sources: list[str] = field(default_factory=list)  # query ids / "ref:<review pmid>"

    @property
    def study_type(self) -> str:
        return classify_study(self.pub_types)

    @property
    def is_study(self) -> bool:
        """False for editorials, comments, letters and errata."""
        return not ({p.lower() for p in self.pub_types} & NON_STUDY)

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"

    def text(self) -> str:
        """Text used for both BM25 and embeddings: title, abstract, MeSH terms."""
        mesh = f" MeSH: {'; '.join(self.mesh)}." if self.mesh else ""
        return f"{self.title}\n{self.abstract}{mesh}".strip()

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> Article:
        known = {k: obj[k] for k in cls.__dataclass_fields__ if k in obj}
        return cls(**known)


def save_articles(articles: Iterable[Article], path: str | Path) -> int:
    """Write one JSON object per line (sorted by PMID for stable diffs); return the count."""
    rows = sorted(articles, key=lambda a: int(a.pmid) if a.pmid.isdigit() else 0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for a in rows:
            fh.write(json.dumps(a.to_json(), ensure_ascii=False) + "\n")
    return len(rows)


def load_articles(path: str | Path) -> list[Article]:
    """Read a JSONL corpus written by :func:`save_articles`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found: download the corpus with `python -m coach_rag.evidence fetch`"
        )
    with p.open(encoding="utf-8") as fh:
        return [Article.from_json(json.loads(line)) for line in fh if line.strip()]
