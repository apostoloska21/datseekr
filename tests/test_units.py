import json
from datetime import date

import httpx
import pytest

from datseekr.discovery.source_ranker import SourceRanker, normalize_url
from datseekr.llm import OllamaLLM, get_llm, parse_json
from datseekr.llm.base import LLMError
from datseekr.schemas.models import FieldSpec, Page, ResearchPlan, SearchResult
from datseekr.scraping.crawler import FetchBlocked, FetchError, HttpxFetcher
from datseekr.scraping.extractor import chunk_text, html_to_text
from datseekr.validation.dates import parse_date
from datseekr.validation.deduplication import dedup_key, merge_records
from datseekr.validation.validator import Validator


@pytest.mark.parametrize("raw,iso", [
    ("2020, October 23", "2020-10-23"),
    ("Released 2021, January 29", "2021-01-29"),
    ("October 23, 2020", "2020-10-23"),
    ("Sept. 18th, 2020", "2020-09-18"),
    ("23 October 2020", "2020-10-23"),
    ("2020-10-23", "2020-10-23"),
    ("23.10.2020", "2020-10-23"),
    ("October 2020", "2020-10"),
    ("2020, October", "2020-10"),
    ("Q3 2021", "2021-Q3"),
    ("2022", "2022"),
])
def test_parse_date(raw, iso):
    assert parse_date(raw).iso == iso


def test_parse_date_none():
    assert parse_date("soon") is None and parse_date(None) is None


def test_parse_json_variants():
    assert parse_json('<think>x</think>{"a": 1}') == {"a": 1}
    assert parse_json('Sure!\n```json\n{"a": [1]}\n```') == {"a": [1]}
    assert parse_json('Here you go: {"a": 2} hope it helps') == {"a": 2}
    with pytest.raises(ValueError):
        parse_json("no json here")


def plan():
    return ResearchPlan(intent="phones", entity="smartphone model",
                        fields=[FieldSpec(name="brand"), FieldSpec(name="model"),
                                FieldSpec(name="release_date", type="date")],
                        key_fields=["brand", "model"], date_field="release_date", date_range=(2020, 2026),
                        exclude_future=True)


def test_dedup_key_strips_brand_prefix():
    assert dedup_key({"brand": "Samsung", "model": "Samsung Galaxy S21"}, ["brand", "model"]) == \
        dedup_key({"brand": "samsung", "model": "Galaxy S21"}, ["brand", "model"])
    assert dedup_key({"brand": None, "model": None}, ["brand", "model"]) is None


def test_merge_records_conflicts_and_precision():
    recs = [
        {"brand": "Apple", "model": "iPhone 12", "release_date": "2020-10", "source_url": "a", "evidence": "e1"},
        {"brand": "Apple", "model": "iPhone 12", "release_date": "2020-10-23", "source_url": "b", "evidence": "e2"},
        {"brand": "Apple", "model": "iPhone 12", "release_date": "2020-11-13", "source_url": "c", "evidence": "e3"},
    ]
    rows = merge_records(recs, plan())
    assert len(rows) == 1
    r = rows[0]
    assert r["release_date"] == "2020-10-23"  # more precise beats partial, prefix not a conflict
    assert r["n_sources"] == 3
    assert r["conflicts"] == {"release_date": ["2020-10-23", "2020-11-13"]}


def test_validator_grounding_and_dates():
    page = Page(url="u", text="Galaxy S21 went on sale on 29 January 2021 in South Korea. "
                              "Galaxy S30 coming soon, expected 2027.")
    v = Validator(plan(), today=date(2026, 11, 29))
    rows, rep = v.validate([
        {"brand": "Galaxy", "model": "S21", "release_date": "2021-01-29", "source_url": "u",
         "evidence": "Galaxy S21 went on sale on 29 January 2021"},
        {"brand": "Galaxy", "model": "S30", "release_date": "expected 2027", "source_url": "u",
         "evidence": "Galaxy S30 coming soon, expected 2027."},
        {"brand": "Galaxy", "model": "S22", "release_date": "2022-02-25", "source_url": "u",
         "evidence": "Galaxy S22 went on sale on 25 February 2022"},
        {"brand": "Galaxy", "model": "S21", "release_date": "2021-01-29", "source_url": "missing", "evidence": "x"},
    ], {"u": page})
    assert [r["model"] for r in rows] == ["S21"]
    assert rows[0]["release_date"] == "2021-01-29"
    assert rep["dropped_not_yet_released"] == 1
    assert rep["dropped_ungrounded_evidence"] == 1
    assert rep["dropped_no_page"] == 1


def test_validator_drops_future_dates():
    page = Page(url="u", text="Phone X launches 2026, December 15 worldwide.")
    v = Validator(plan(), today=date(2026, 11, 29))
    rows, rep = v.validate([{"brand": "Phone", "model": "X", "release_date": "2026, December 15",
                             "source_url": "u", "evidence": "Phone X launches 2026, December 15 worldwide."}],
                           {"u": page})
    assert rows == [] and rep["dropped_future_date"] == 1


def test_ranker_blocks_dedupes_and_prefers():
    p = plan().model_copy(update={"preferred_domains": ["gsmarena.com"]})
    hits = [
        SearchResult(url="https://www.youtube.com/watch?v=1", title="phones", rank=0),
        SearchResult(url="https://blog.example.org/a?utm_source=t", title="smartphone release dates 2021", rank=1),
        SearchResult(url="https://blog.example.org/a", title="dup", rank=5),
        SearchResult(url="https://www.gsmarena.com/samsung.php", title="Samsung", rank=9),
        SearchResult(url="https://x.com/file.pdf", title="pdf", rank=2),
    ]
    ranked = SourceRanker().rank(hits, p)
    assert {s.url for s in ranked} == {"https://gsmarena.com/samsung.php", "https://blog.example.org/a"}
    gsm = next(s for s in ranked if "gsmarena" in s.url)
    assert gsm.score > 1.0  # preferred-domain bonus despite rank 9
    assert normalize_url("https://WWW.A.com/x/?utm_medium=1&id=2#frag") == "https://a.com/x?id=2"


def test_html_to_text_keeps_tables():
    html = "<html><head><title>T</title></head><body><nav>menu</nav><table>" \
           "<tr><th>Model</th><th>Released</th></tr><tr><td>Pixel 5</td><td>2020, October 15</td></tr>" \
           "</table><script>x()</script></body></html>"
    title, text = html_to_text(html)
    assert title == "T"
    assert "Pixel 5 | 2020, October 15" in text
    assert "x()" not in text


def test_chunk_text():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(500))
    chunks = chunk_text(text, size=2000, overlap=100)
    assert len(chunks) > 5 and all(len(c) <= 2000 for c in chunks)
    assert chunk_text("short") == ["short"]


async def test_httpx_fetcher_robots_and_errors():
    body = "<html><title>P</title><body><p>" + "Release info. " * 50 + "</p></body></html>"

    def handler(request: httpx.Request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private")
        if request.url.path == "/ok":
            return httpx.Response(200, text=body, headers={"content-type": "text/html"})
        if request.url.path == "/pdf":
            return httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    f = HttpxFetcher(transport=httpx.MockTransport(handler))
    page = await f.afetch("https://site.test/ok")
    assert page.title == "P" and "Release info." in page.text
    with pytest.raises(FetchBlocked):
        await f.afetch("https://site.test/private/x")
    with pytest.raises(FetchError, match="content-type"):
        await f.afetch("https://site.test/pdf")
    with pytest.raises(FetchError, match="404"):
        await f.afetch("https://site.test/missing")
    many = await f.afetch_many(["https://site.test/ok", "https://site.test/missing"])
    assert isinstance(many["https://site.test/missing"], FetchError)
    await f.aclose()


async def test_ollama_payload_and_errors():
    seen = {}

    def handler(request: httpx.Request):
        seen.update(json.loads(request.content))
        if seen["model"] == "missing":
            return httpx.Response(404, json={"error": "model not found"})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": '{"ok": true}'}})

    llm = OllamaLLM("qwen3:4b", host="localhost:11434", transport=httpx.MockTransport(handler))
    assert await llm.ajson("hi", system="sys", json_schema={"type": "object"}) == {"ok": True}
    assert seen["format"] == {"type": "object"} and seen["think"] is False
    assert seen["options"]["num_ctx"] == 8192 and seen["messages"][0]["role"] == "system"
    assert llm.host == "http://localhost:11434"
    await llm.aclose()

    bad = OllamaLLM("missing", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="ollama pull missing"):
        await bad.acomplete("hi")
    await bad.aclose()


def test_get_llm():
    assert isinstance(get_llm("ollama", "qwen3:4b"), OllamaLLM)
    with pytest.raises(ValueError):
        get_llm("nope")
