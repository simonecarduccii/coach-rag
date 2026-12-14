"""NCBI PubMed E-utilities client (esearch + efetch), following NCBI's usage policy.

- At most 3 requests/s without an API key, 10/s with ``NCBI_API_KEY`` (we stay below).
- Every request carries ``tool``; ``email`` is sent only if ``NCBI_EMAIL`` is set.
- Large fetches go by POST in batches of 200 PMIDs.

See https://www.ncbi.nlm.nih.gov/books/NBK25497/ (usage guidelines and requirements).
"""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator

from coach_rag.evidence.corpus import Article
from coach_rag.evidence.http import Client, HttpError

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "coach-rag"
FETCH_BATCH = 200
MAX_ESEARCH = 9999  # esearch's retstart+retmax ceiling without the history server


def make_client() -> Client:
    """Client paced for NCBI: 0.4 s between calls (0.12 s with an API key)."""
    return Client(min_interval=0.12 if os.environ.get("NCBI_API_KEY") else 0.4)


def _base_params() -> dict[str, str]:
    params = {"db": "pubmed", "tool": TOOL}
    if os.environ.get("NCBI_EMAIL"):
        params["email"] = os.environ["NCBI_EMAIL"]
    if os.environ.get("NCBI_API_KEY"):
        params["api_key"] = os.environ["NCBI_API_KEY"]
    return params


def esearch(
    client: Client,
    term: str,
    retmax: int = 1000,
    sort: str = "relevance",
    mindate: int | None = None,
    maxdate: int | None = None,
) -> list[str]:
    """PMIDs matching ``term`` (PubMed query syntax), best first, at most ``retmax``."""
    params = _base_params() | {
        "term": term,
        "retmax": str(min(retmax, MAX_ESEARCH)),
        "retmode": "json",
        "sort": sort,
    }
    if mindate is not None or maxdate is not None:
        params |= {
            "datetype": "pdat",
            "mindate": str(mindate or 1900),
            "maxdate": str(maxdate or 3000),
        }
    body = json.loads(client.request(f"{EUTILS}/esearch.fcgi", params))
    result = body.get("esearchresult", {})
    if "ERROR" in result:
        raise HttpError(f"esearch error for {term!r}: {result['ERROR']}")
    return [str(p) for p in result.get("idlist", [])]


def _text(el: ET.Element | None) -> str:
    """All text inside an element (keeps <i>, <sup>... content), whitespace-normalised."""
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _year(article: ET.Element) -> int | None:
    for path in (
        ".//Article/Journal/JournalIssue/PubDate/Year",
        ".//Article/ArticleDate/Year",
        ".//Article/Journal/JournalIssue/PubDate/MedlineDate",
        ".//PubmedData/History/PubMedPubDate[@PubStatus='pubmed']/Year",
    ):
        match = re.search(r"(19|20)\d{2}", _text(article.find(path)))
        if match:
            return int(match.group(0))
    return None


def parse_article(el: ET.Element) -> Article | None:
    """Turn one ``<PubmedArticle>`` into an :class:`Article` (``None`` if it has no PMID)."""
    pmid = _text(el.find(".//MedlineCitation/PMID"))
    if not pmid:
        return None
    parts = []
    for node in el.findall(".//Article/Abstract/AbstractText"):
        label, body = node.get("Label"), _text(node)
        if body:
            parts.append(f"{label.upper()}: {body}" if label else body)
    doi = ""
    for aid in el.findall(".//PubmedData/ArticleIdList/ArticleId"):
        if aid.get("IdType") == "doi":
            doi = _text(aid)
    return Article(
        pmid=pmid,
        title=_text(el.find(".//Article/ArticleTitle")),
        abstract=" ".join(parts),
        year=_year(el),
        journal=_text(el.find(".//Article/Journal/ISOAbbreviation"))
        or _text(el.find(".//Article/Journal/Title")),
        pub_types=[_text(p) for p in el.findall(".//PublicationTypeList/PublicationType")],
        mesh=[_text(m) for m in el.findall(".//MeshHeadingList/MeshHeading/DescriptorName")],
        doi=doi,
    )


def parse_efetch(xml: bytes) -> list[Article]:
    """Parse an efetch ``PubmedArticleSet`` document."""
    root = ET.fromstring(xml)
    return [a for el in root.iter("PubmedArticle") if (a := parse_article(el)) is not None]


def _batches(items: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def efetch(client: Client, pmids: Iterable[str], batch: int = FETCH_BATCH) -> list[Article]:
    """Full records for ``pmids`` (deduplicated, order not guaranteed)."""
    ids = list(dict.fromkeys(pmids))
    out: list[Article] = []
    for chunk in _batches(ids, batch):
        params = _base_params() | {"id": ",".join(chunk), "retmode": "xml"}
        out.extend(parse_efetch(client.request(f"{EUTILS}/efetch.fcgi", params, post=True)))
    return out
