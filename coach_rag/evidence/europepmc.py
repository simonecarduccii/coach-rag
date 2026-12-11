"""Europe PMC REST client: which reviews have a reference list, and their cited PMIDs.

Europe PMC's robots.txt asks crawlers for ``Crawl-Delay: 10``; we honour it for every
request to www.ebi.ac.uk, so building the evaluation set is slow but polite.
See https://europepmc.org/RestfulWebService.
"""

from __future__ import annotations

from collections.abc import Iterable

from coach_rag.evidence.http import Client

REST = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CRAWL_DELAY = 10.0
SEARCH_BATCH = 100
# pageSize=1000 takes ~30 s server-side; 100 answers in ~0.3 s, so page through instead.
REF_PAGE = 100


def make_client(min_interval: float = CRAWL_DELAY) -> Client:
    return Client(min_interval=min_interval)


def with_reference_list(client: Client, pmids: Iterable[str]) -> set[str]:
    """Subset of ``pmids`` for which Europe PMC holds a reference list."""
    ids = list(dict.fromkeys(pmids))
    found: set[str] = set()
    for i in range(0, len(ids), SEARCH_BATCH):
        chunk = ids[i : i + SEARCH_BATCH]
        query = f"SRC:MED AND HAS_REFLIST:Y AND EXT_ID:({' OR '.join(chunk)})"
        body = client.get_json(
            f"{REST}/search",
            {
                "query": query,
                "format": "json",
                "pageSize": str(SEARCH_BATCH),
                "resultType": "idlist",
            },
        )
        for row in body.get("resultList", {}).get("result", []):
            if row.get("source") == "MED" and row.get("id"):
                found.add(str(row["id"]))
    return found


def references(client: Client, pmid: str) -> list[str]:
    """PMIDs cited by ``pmid`` (references Europe PMC could match to MEDLINE), in order."""
    out: list[str] = []
    page = 1
    while True:
        body = client.get_json(
            f"{REST}/MED/{pmid}/references",
            {"format": "json", "page": str(page), "pageSize": str(REF_PAGE)},
        )
        refs = body.get("referenceList", {}).get("reference", [])
        out.extend(str(r["id"]) for r in refs if r.get("source") == "MED" and r.get("id"))
        total = int(body.get("hitCount", 0) or 0)
        if len(refs) < REF_PAGE or page * REF_PAGE >= total:
            return list(dict.fromkeys(out))
        page += 1
