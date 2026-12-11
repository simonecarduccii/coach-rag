"""Corpus download and eval-set construction, with all network access faked."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from coach_rag.evidence import collect, europepmc, pubmed
from coach_rag.evidence.collect import (
    Collector,
    Paths,
    extract_objective,
    gold_studies,
    load_evalset,
    split_ids,
)
from coach_rag.evidence.corpus import Article, classify_study, load_articles, save_articles
from coach_rag.evidence.http import Client, HttpError, RateLimiter

EFETCH_XML = b"""<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle>
  <MedlineCitation>
   <PMID>2000001</PMID>
   <Article>
    <Journal><JournalIssue><PubDate><Year>2018</Year></PubDate></JournalIssue>
     <Title>Journal of Fakes</Title><ISOAbbreviation>J Fakes</ISOAbbreviation></Journal>
    <ArticleTitle>Taper and <i>performance</i></ArticleTitle>
    <Abstract>
     <AbstractText Label="Objective">To test tapers.</AbstractText>
     <AbstractText Label="Results">It   worked.</AbstractText>
    </Abstract>
    <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType>
    </PublicationTypeList>
   </Article>
   <MeshHeadingList><MeshHeading><DescriptorName>Running</DescriptorName></MeshHeading>
   </MeshHeadingList>
  </MedlineCitation>
  <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId></ArticleIdList>
  </PubmedData>
 </PubmedArticle>
 <PubmedArticle>
  <MedlineCitation><PMID>2000002</PMID>
   <Article><Journal><JournalIssue><PubDate><MedlineDate>1999 Jan-Feb</MedlineDate></PubDate>
   </JournalIssue><Title>Other</Title></Journal><ArticleTitle>No abstract</ArticleTitle>
   </Article></MedlineCitation>
 </PubmedArticle>
 <PubmedArticle><MedlineCitation><Article><ArticleTitle>no pmid</ArticleTitle></Article>
 </MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class FakeClient(Client):
    """Records requests and answers from a function of (url, params)."""

    def __init__(self, answer: Any) -> None:
        super().__init__(0.0, sleep=lambda s: None)
        self.answer = answer
        self.calls: list[tuple[str, dict[str, str], bool]] = []

    def request(self, url: str, params: dict[str, str] | None = None, post: bool = False) -> bytes:
        self.calls.append((url, dict(params or {}), post))
        out = self.answer(url, params or {})
        return out if isinstance(out, bytes) else json.dumps(out).encode()


# --- http ----------------------------------------------------------------------------------


def test_rate_limiter_waits_between_calls():
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    lim = RateLimiter(1.0, clock=lambda: now[0], sleep=sleep)
    lim.wait()
    now[0] += 0.25
    lim.wait()
    now[0] += 5
    lim.wait()
    assert slept == [0.75]


def test_client_retries_then_succeeds_and_sets_user_agent():
    attempts: list[Any] = []

    def opener(req: Any, timeout: float) -> _Resp:
        attempts.append(req)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, None)  # type: ignore[arg-type]
        if len(attempts) == 2:
            raise urllib.error.URLError("reset")
        return _Resp(b'{"ok": true}')

    c = Client(0.0, sleep=lambda s: None, opener=opener)
    assert c.get_json("http://x/api", {"a": "1"}) == {"ok": True}
    assert attempts[0].full_url == "http://x/api?a=1"
    assert "coach-rag" in attempts[0].get_header("User-agent")
    post = Client(0.0, sleep=lambda s: None, opener=lambda r, timeout: _Resp(r.data))
    assert post.request("http://x", {"id": "1,2"}, post=True) == b"id=1%2C2"


def test_client_gives_up_and_rejects_bad_json():
    def not_found(req: Any, timeout: float) -> _Resp:
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)  # type: ignore[arg-type]

    with pytest.raises(HttpError, match="404"):
        Client(0.0, sleep=lambda s: None, opener=not_found).request("http://x")

    def down(req: Any, timeout: float) -> _Resp:
        raise TimeoutError

    with pytest.raises(HttpError, match="3 attempts"):
        Client(0.0, retries=2, sleep=lambda s: None, opener=down).request("http://x")
    bad = Client(0.0, sleep=lambda s: None, opener=lambda r, timeout: _Resp(b"<html>"))
    with pytest.raises(HttpError, match="invalid JSON"):
        bad.get_json("http://x")


# --- pubmed / europepmc --------------------------------------------------------------------


def test_parse_efetch_reads_fields():
    arts = pubmed.parse_efetch(EFETCH_XML)
    assert [a.pmid for a in arts] == ["2000001", "2000002"]
    a = arts[0]
    assert a.title == "Taper and performance"
    assert a.abstract == "OBJECTIVE: To test tapers. RESULTS: It worked."
    assert (a.year, a.journal, a.doi, a.mesh) == (2018, "J Fakes", "10.1/x", ["Running"])
    assert a.study_type == "rct"
    assert arts[1].year == 1999 and arts[1].journal == "Other" and arts[1].abstract == ""


def test_esearch_and_efetch_requests(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "someone@example.org")
    monkeypatch.setenv("NCBI_API_KEY", "k")
    assert pubmed.make_client().limiter.min_interval < 0.2
    c = FakeClient(
        lambda url, p: {"esearchresult": {"idlist": ["1", "2"]}} if "esearch" in url else EFETCH_XML
    )
    assert pubmed.esearch(c, "taper", retmax=20000, mindate=2000) == ["1", "2"]
    _url, params, _ = c.calls[0]
    assert (
        params["retmax"] == "9999" and params["mindate"] == "2000" and params["tool"] == "coach-rag"
    )
    assert params["email"] == "someone@example.org" and params["api_key"] == "k"
    arts = pubmed.efetch(c, ["1", "2", "3", "1"], batch=2)
    assert len([call for call in c.calls if "efetch" in call[0]]) == 2 and all(
        call[2] for call in c.calls[1:]
    )
    assert len(arts) == 4  # the fake returns the same two records per batch
    err = FakeClient(lambda url, p: {"esearchresult": {"ERROR": "bad term"}})
    with pytest.raises(HttpError, match="bad term"):
        pubmed.esearch(err, "x")


def test_europepmc_reflist_and_paged_references():
    c = FakeClient(
        lambda url, p: {"resultList": {"result": [{"source": "MED", "id": "11"}, {"id": None}]}}
    )
    assert europepmc.with_reference_list(c, ["11", "12"]) == {"11"}
    assert "HAS_REFLIST:Y" in c.calls[0][1]["query"]
    pages = {
        "1": [{"source": "MED", "id": str(i)} for i in range(100)],
        "2": [
            {"source": "MED", "id": "5"},
            {"source": "PMC", "id": "x"},
            {"source": "MED", "id": "500"},
        ],
    }
    c2 = FakeClient(
        lambda url, p: {"hitCount": 103, "referenceList": {"reference": pages[p["page"]]}}
    )
    refs = europepmc.references(c2, "99")
    assert refs[-1] == "500" and len(refs) == 101 and len(c2.calls) == 2
    assert europepmc.make_client().limiter.min_interval == europepmc.CRAWL_DELAY


# --- corpus --------------------------------------------------------------------------------


def test_classify_and_article_helpers(tmp_path, articles):
    assert classify_study(["Review", "Meta-Analysis"]) == "meta_analysis"
    assert classify_study(["Journal Article"]) == "other"
    assert classify_study(["Comparative Study"]) == "observational"
    letter = articles[-1]
    assert not letter.is_study and articles[0].is_study
    assert articles[0].url.endswith("/1000001/") and "MeSH: Running" in articles[0].text()
    path = tmp_path / "c.jsonl"
    assert save_articles(reversed(articles), path) == len(articles)
    back = load_articles(path)
    assert [a.pmid for a in back] == sorted(a.pmid for a in articles)
    assert Article.from_json({**articles[0].to_json(), "extra": 1}).pmid == "1000001"
    with pytest.raises(FileNotFoundError, match="fetch"):
        load_articles(tmp_path / "missing.jsonl")


# --- eval set ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("abstract", "expected", "source"),
    [
        (
            "BACKGROUND: Tapers matter. OBJECTIVE: This systematic review aimed to quantify "
            "taper effects. METHODS: Search.",
            "to quantify taper effects.",
            "objective_section",
        ),
        ("PURPOSE: Compare HRV methods. RESULTS: x.", "Compare HRV methods.", "objective_section"),
        (
            "Runners get hurt. The aim of this meta-analysis was to pool injury rates. We did.",
            "to pool injury rates.",
            "objective_sentence",
        ),
        (
            "We aimed to review sleep studies. Done.",
            "to review sleep studies.",
            "objective_sentence",
        ),
        ("Nothing stated here.", "Review title", "title"),
    ],
)
def test_extract_objective(abstract, expected, source):
    art = Article("1", "Review title", abstract)
    assert extract_objective(art) == (expected, source)


def test_gold_studies_filters_reviews_letters_and_newer(articles):
    review = Article("9", "R", "x", year=2016)
    gold = gold_studies(review, articles)
    # primary studies up to 2016 qualify; meta-analysis, letter and newer studies do not
    assert gold == ["1000001", "1000004", "1000006"]


def test_split_is_deterministic_and_disjoint():
    ids = [str(i) for i in range(100, 120)]
    a, b = split_ids(ids, 13, 0.4), split_ids(reversed(ids), 13, 0.4)
    assert a == b and len(a["dev"]) == 8 and not set(a["dev"]) & set(a["test"])
    assert split_ids(ids, 14, 0.4) != a


def _paths(tmp_path: Path) -> Paths:
    q = tmp_path / "queries.json"
    q.write_text(
        json.dumps(
            {
                "common_filter": "hasabstract",
                "mindate": 1990,
                "maxdate": 2026,
                "queries": [{"id": "taper", "term": "taper*", "retmax": 10}],
                "reviews": {"term": "review", "mindate": 2010, "maxdate": 2025, "retmax": 10},
            }
        )
    )
    return Paths(tmp_path / "data", q, tmp_path / "split.json", tmp_path / "snap.json")


def _fake_world(monkeypatch, articles):
    reviews = {
        "900": Article(
            "900",
            "Taper review",
            "OBJECTIVE: To pool taper trials.",
            2022,
            pub_types=["Systematic Review"],
        ),
        "901": Article("901", "Tiny review", "x", 2022, pub_types=["Systematic Review"]),
    }
    pool = {a.pmid: a for a in articles} | reviews
    extra = [Article(f"30000{i}", f"Trial {i}", f"Runners trial {i}.", 2010 + i) for i in range(4)]
    pool |= {a.pmid: a for a in extra}

    def esearch(client, term, retmax, **kw):
        return (
            ["900", "901", "902"] if "review" in term else ["1000001", "1000002", "300000", "900"]
        )

    monkeypatch.setattr(collect.pubmed, "esearch", esearch)
    monkeypatch.setattr(
        collect.pubmed,
        "efetch",
        lambda client, ids: [Article.from_json(pool[p].to_json()) for p in ids if p in pool],
    )
    monkeypatch.setattr(
        collect.europepmc, "with_reference_list", lambda c, ids: {"900", "901", "902"}
    )
    refs = {"900": ["1000001", "1000004", "1000005", *[a.pmid for a in extra]], "901": ["1000002"]}
    calls: list[str] = []

    def references(client, pmid):
        calls.append(pmid)
        if pmid == "902":
            raise HttpError("503")
        return refs[pmid]

    monkeypatch.setattr(collect.europepmc, "references", references)
    return calls


def test_collector_build_and_snapshot_roundtrip(tmp_path, monkeypatch, articles):
    calls = _fake_world(monkeypatch, articles)
    paths = _paths(tmp_path)
    logs: list[str] = []
    col = Collector(paths, FakeClient(None), FakeClient(None), logs.append, dev_fraction=0.0)
    corpus, questions = col.build()
    pmids = {a.pmid for a in corpus}
    assert "900" not in pmids and "901" not in pmids  # eval reviews never indexed
    assert {"1000001", "1000002", "1000004", "300000"} <= pmids
    assert [q.review_pmid for q in questions] == ["900"]  # 901 has < 5 gold studies
    q = questions[0]
    assert q.question == "To pool taper trials." and q.split == "test"
    assert "1000005" not in q.gold and len(q.gold) == 6
    split = json.loads(paths.split.read_text())
    assert split["counts"] == {"dev": 0, "test": 1} and "question" not in split["reviews"][0]
    assert load_evalset(paths.evalset, "test")[0].gold == q.gold
    assert load_evalset(paths.evalset, "dev") == []
    sources = {a.pmid: a.sources for a in load_articles(paths.corpus)}
    assert sources["1000001"] == ["taper", "ref:900"]
    # second build: references come from the cache, not from Europe PMC
    col2 = Collector(paths, FakeClient(None), FakeClient(None), logs.append, dev_fraction=0.0)
    col2.build()
    assert calls == ["900", "901", "902", "902"]
    # snapshot mode re-downloads exactly the committed IDs
    col3 = Collector(paths, FakeClient(None), FakeClient(None), logs.append)
    corpus3, q3 = col3.build(from_snapshot=True)
    assert {a.pmid for a in corpus3} == pmids and q3[0].gold == q.gold
    with pytest.raises(FileNotFoundError):
        load_evalset(tmp_path / "nope.jsonl")
    assert collect.default_paths(tmp_path).corpus.name == "corpus.jsonl"
    assert collect.default_paths(tmp_path, quick=True).split.parent.name == "pubmed-quick"
    # quick mode: only reviews already in the reference cache, topic queries capped
    col4 = Collector(
        paths,
        FakeClient(None),
        FakeClient(None),
        logs.append,
        cached_only=True,
        topic_limit=1,
        max_reviews=1,
    )
    _corpus4, q4 = col4.build()
    assert [q.review_pmid for q in q4] == ["900"] and calls == ["900", "901", "902", "902"]
    assert collect.make_collector(tmp_path, log=logs.append).max_reviews == 260
    quick = collect.make_collector(tmp_path, log=logs.append, quick=True)
    assert quick.references_path == collect.default_paths(tmp_path).references
    strict = Collector(
        paths,
        FakeClient(None),
        FakeClient(None),
        logs.append,
        cached_only=True,
        min_topic_overlap=0.9,
    )
    assert strict.build()[1] == [] and "1 dropped as off-topic" in logs[-2]
