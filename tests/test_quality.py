"""Fixes from the first successful real run (2026-11-30): speed, off-topic rows, spelling, empty searches."""

import json

from datseekr.agents.researcher import shorten_query
from datseekr.llm.base import BaseLLM, LLMError, LLMTimeout
from datseekr.schemas.models import Page, ResearchPlan
from datseekr.scraping.extractor import Extractor
from datseekr.validation.deduplication import merge_records
from datseekr.validation.relevance import RelevanceFilter
from tests.conftest import PLAN, TODAY, FakeSearch
from tests.test_pipeline import QUERY, make, models

PLAN_OBJ = ResearchPlan(**{k: v for k, v in PLAN.items() if k not in {"start_year", "end_year"}},
                        date_range=(2020, 2026))


# ------------------------------------------------------------------ 2. topic check

def _with_google(**kw):
    from tests.conftest import FakeLLM
    plan = {**PLAN, "search_queries": [*PLAN["search_queries"], "google pixel release dates"]}
    return make("ai", llm=FakeLLM(plan=plan), **kw).scrape(QUERY)


def test_off_topic_rows_are_dropped_by_topic_check():
    result = _with_google(topic_check=True)
    got = models(result)
    assert ("Google", "Pixel 5") in got
    assert ("Rockstar Games", "GTA VI") not in got
    assert result.metadata["validation"]["dropped_off_topic"] == 1
    assert "topic check" in result.research_report


def test_topic_check_is_off_by_default():
    result = _with_google()
    assert ("Rockstar Games", "GTA VI") in models(result)  # grounded on the page, so only the topic check stops it


class _BrokenLLM(BaseLLM):
    async def acomplete(self, prompt, *, system=None, json_schema=None):
        raise LLMError("down")


async def test_topic_check_keeps_rows_when_llm_fails():
    rows = [{"brand": "Apple", "model": "iPhone 12", "evidence": "x"}]
    kept, dropped = await RelevanceFilter(_BrokenLLM("m")).afilter(rows, PLAN_OBJ)
    assert kept == rows and dropped == []


# ------------------------------------------------------------------ 1. speed: chunking + timeout split

class _SlowOnLongChunks(BaseLLM):
    """Times out when a chunk is long, answers on short ones (like qwen3:4b on a big Wikipedia table)."""

    def __init__(self, limit):
        super().__init__("slow")
        self.limit = limit
        self.sizes = []

    async def acomplete(self, prompt, *, system=None, json_schema=None):
        text = prompt.split('PAGE TEXT:\n"""\n', 1)[1]
        self.sizes.append(len(text))
        if len(text) > self.limit:
            raise LLMTimeout("timed out")
        rows = [{"brand": "Samsung", "model": line.split(" |")[0], "announcement_date": None,
                 "release_date": None, "release_country": None, "evidence": line}
                for line in text.splitlines() if line.startswith("Galaxy")]
        return json.dumps({"records": rows})


async def test_timed_out_chunk_is_split_and_retried():
    text = "\n".join(f"Galaxy A{i} | 2021 | Worldwide" for i in range(120))  # ~3.5k chars
    llm = _SlowOnLongChunks(limit=2500)
    ex = Extractor(llm, chunk_chars=6000)
    recs = await ex.aextract(Page(url="https://x.com/a", text=text), PLAN_OBJ)
    assert ex.timeouts == 1
    assert {r["model"] for r in recs} >= {"Galaxy A0", "Galaxy A119"}  # nothing lost from either half


async def test_default_chunks_are_small():
    text = "\n".join(f"Galaxy A{i} | 2021 | Worldwide" for i in range(400))
    llm = _SlowOnLongChunks(limit=10_000)
    await Extractor(llm).aextract(Page(url="https://x.com/a", text=text), PLAN_OBJ)
    assert max(llm.sizes) <= 3500 and len(llm.sizes) > 1


# ------------------------------------------------------------------ 3. spelling

def test_same_name_different_case_is_one_spelling():
    base = {"announcement_date": None, "release_date": None, "release_country": None, "evidence": "e"}
    recs = [
        {**base, "brand": "POCO", "model": "F5", "source_url": "https://a.com"},
        {**base, "brand": "Poco", "model": "X6", "source_url": "https://b.com"},
        {**base, "brand": "Poco", "model": "f5", "source_url": "https://c.com"},
    ]
    rows = merge_records(recs, PLAN_OBJ)
    assert {r["brand"] for r in rows} == {"Poco"}
    f5 = next(r for r in rows if r["model"].lower() == "f5")
    assert f5["n_sources"] == 2


# ------------------------------------------------------------------ 4. empty search results

def test_shorten_query():
    long = QUERY.strip() + " 2021"
    assert shorten_query(long) == "smartphones commercially released 2021"
    assert shorten_query("samsung phones 2021") is None


class _EmptyForLongQueries(FakeSearch):
    async def asearch(self, query, max_results=10):
        if len(query.split()) > 8:
            self.queries.append(query)
            return []
        return await super().asearch(query, max_results)


def test_empty_search_is_retried_with_short_query():
    from datseekr import WebScout
    from tests.conftest import TODAY, FakeFetcher, FakeLLM

    plan = {**PLAN, "search_queries": ["Find every smartphone commercially released in the world between 2020 and 2026"]}
    search = _EmptyForLongQueries()
    scout = WebScout(mode="ai", llm=FakeLLM(plan=plan), search=search, fetcher=FakeFetcher(), today=TODAY)
    result = scout.scrape(QUERY)
    assert any(len(q.split()) <= 8 for q in search.queries)
    assert result.data  # the short query found the phone pages


# ------------------------------------------------------------------ follow-ups from the PR #2 real run (2026-12-03)

def test_topic_check_report_names_removed_rows():
    result = _with_google(topic_check=True)
    assert result.metadata["off_topic"] == [
        {"item": "Rockstar Games GTA VI", "source_url": "https://blog.example.com/google-pixel"}]
    assert "Rockstar Games GTA VI" in result.research_report


def test_topic_check_prompt_uses_names_only():
    from datseekr.validation.relevance import relevance_prompt

    rows = [{"brand": "Apple", "model": "iPhone 12 Pro", "evidence": "iPhone 12 Pro | A14 | 6 GB | 2020"}]
    prompt = relevance_prompt(rows, PLAN_OBJ)
    assert "0. Apple iPhone 12 Pro" in prompt and "A14" not in prompt
    assert "not sure, answer match=true" in prompt


def test_one_llm_call_at_a_time_and_long_timeout_by_default():
    from datseekr.llm.ollama import OllamaLLM

    assert Extractor(_BrokenLLM("m"))._sem._value == 1
    assert OllamaLLM().timeout == 300


def test_shorten_query_keeps_list_of():
    assert shorten_query("list of smartphones by brand and release year 2020-2026") == \
        "list of smartphones by brand and 2026"


async def test_duckduckgo_retries_empty_result_with_other_engines():
    from datseekr.discovery.search import DuckDuckGoSearch

    class _Ddg(DuckDuckGoSearch):
        def __init__(self):
            super().__init__(delay=0)
            self.backends = []

        def _ddgs_text(self, query, max_results, backend):
            self.backends.append(backend)
            if backend == "auto":
                raise RuntimeError("No results found.")
            return [{"href": "https://a.com/x", "title": "A", "body": "b"}]

    ddg = _Ddg()
    hits = await ddg.asearch("phones 2021")
    assert ddg.backends == ["auto", "yahoo,brave,startpage"]
    assert [h.url for h in hits] == ["https://a.com/x"]


def test_module_level_scrape_shortcut():
    import datseekr
    from tests.conftest import TODAY, FakeFetcher, FakeLLM

    result = datseekr.scrape(QUERY, mode="autonomous", llm=FakeLLM(), search=FakeSearch(),
                             fetcher=FakeFetcher(), today=TODAY)
    assert result.metadata["mode"] == "autonomous" and result.data


# ------------------------------------------------------------------ speed option and brand names (2026-12-03)

def test_speed_presets():
    import pytest as _pytest

    fast = make("ai").scrape(QUERY)
    assert fast.metadata["speed"] == "fast" and fast.metadata["time_limit_s"] == 1800
    thorough = make("ai", speed="thorough").scrape(QUERY)
    assert thorough.metadata["speed"] == "thorough" and thorough.metadata["time_limit_s"] is None
    assert make("ai").scrape(QUERY, speed="thorough", time_limit=60).metadata["time_limit_s"] == 60
    with _pytest.raises(ValueError):
        make("ai", speed="turbo")


async def test_fast_reads_fewer_chunks_per_page():
    text = "\n".join(f"Galaxy A{i} | 2021 | Worldwide" for i in range(400))
    llm = _SlowOnLongChunks(limit=10_000)
    await Extractor(llm, max_chunks_per_page=3).aextract(Page(url="https://x.com/a", text=text), PLAN_OBJ)
    assert len(llm.sizes) == 3


def test_company_suffixes_are_unified_but_product_names_are_not():
    base = {"announcement_date": None, "release_date": None, "release_country": None, "evidence": "e"}
    recs = [{**base, "brand": "Motorola Mobility", "model": f"Edge {i}", "source_url": "https://a.com"} for i in range(3)]
    recs += [{**base, "brand": "Motorola", "model": "Razr 50", "source_url": "https://b.com"},
             {**base, "brand": "Samsung", "model": "Galaxy S21", "source_url": "https://b.com"},
             {**base, "brand": "Samsung", "model": "Galaxy S21 Ultra", "source_url": "https://b.com"}]
    rows = merge_records(recs, PLAN_OBJ)
    assert {r["brand"] for r in rows} == {"Motorola Mobility", "Samsung"}
    assert {r["model"] for r in rows} >= {"Galaxy S21", "Galaxy S21 Ultra"}


def test_prompt_asks_for_company_and_one_item_per_record():
    from datseekr.scraping.extractor import extraction_prompt

    prompt = extraction_prompt(PLAN_OBJ, Page(url="https://x.com", text="t"), "t")
    assert "never a product line" in prompt and "One record per item" in prompt


# ------------------------------------------------------------------ PR #4 real run (2026-12-03): 44 min with a 30 min limit

async def test_time_limit_is_checked_per_chunk():
    import time

    text = "\n".join(f"Galaxy A{i} | 2021 | Worldwide" for i in range(400))
    llm = _SlowOnLongChunks(limit=10_000)
    ex = Extractor(llm, max_chunks_per_page=3)
    ex.deadline = time.monotonic() - 1  # already passed while the page waited in the queue
    assert await ex.aextract(Page(url="https://x.com/a", text=text), PLAN_OBJ) == []
    assert llm.sizes == [] and ex.skipped_chunks == 3


def test_rows_where_brand_equals_model_are_dropped():
    from datseekr.validation.validator import Validator

    page = Page(url="https://w.org/brands", text="AEG | Germany\nApple iPhone 12 | released October 23, 2020")
    recs = [
        {"brand": "AEG", "model": "AEG", "announcement_date": None, "release_date": None,
         "release_country": "Germany", "evidence": "AEG | Germany", "source_url": page.url},
        {"brand": "Apple", "model": "iPhone 12", "announcement_date": None, "release_date": "October 23, 2020",
         "release_country": None, "evidence": "Apple iPhone 12 | released October 23, 2020", "source_url": page.url},
    ]
    kept, report = Validator(PLAN_OBJ, today=TODAY).validate(recs, {page.url: page})
    assert [r["model"] for r in kept] == ["iPhone 12"]
    assert report["dropped_key_repeated"] == 1


# ------------------------------------------------------------------ leftovers from the 2026-12-03 final run

def _row(brand, model, url="https://a.com", release=None):
    return {"brand": brand, "model": model, "announcement_date": None, "release_date": release,
            "release_country": None, "evidence": "e", "source_url": url}


def test_variant_lists_become_one_row_each():
    from datseekr.validation.deduplication import split_variants

    assert split_variants("Redmi K60/Pro") == ["Redmi K60", "Redmi K60 Pro"]
    assert split_variants("Pixel 11 Series (Base, Pro, Pro XL)") == ["Pixel 11", "Pixel 11 Pro", "Pixel 11 Pro XL"]
    assert split_variants("Redmi K70/K70E/Pro") == ["Redmi K70", "Redmi K70E", "Redmi K70 Pro"]
    for keep in ("AC/DC", "Z Flip 5/6", "Galaxy S26 Series", "Phone (3a)", "Redmi Note 13 5G (China)/Pro 5G"):
        assert split_variants(keep) == [keep]
    rows = merge_records([_row("Xiaomi", "Redmi K60/Pro")], PLAN_OBJ)
    assert sorted(r["model"] for r in rows) == ["Redmi K60", "Redmi K60 Pro"]


def test_product_line_brand_is_relabelled_only_from_other_scraped_rows():
    recs = [_row("Apple", "iPhone 12", "https://wiki.org"), _row("iPhone", "12", "https://mobileburn.com"),
            _row("Samsung", "Galaxy S20", "https://wiki.org"), _row("Galaxy S", "S20", "https://mobileburn.com"),
            _row("iPhone", "99", "https://mobileburn.com")]  # no other page names an "iPhone 99": left as is
    rows = merge_records(recs, PLAN_OBJ)
    got = {(r["brand"], r["model"]): r["n_sources"] for r in rows}
    assert got[("Apple", "iPhone 12")] == 2 and got[("Samsung", "Galaxy S20")] == 2
    assert ("iPhone", "99") in got


def test_dates_without_year_are_blanked():
    from datseekr.validation.validator import Validator

    page = Page(url="https://x.com", text="Samsung Galaxy A55 | released March 11")
    rec = {**_row("Samsung", "Galaxy A55", "https://x.com", release="March 11"),
           "evidence": "Galaxy A55 | released March 11"}
    kept, report = Validator(PLAN_OBJ, today=TODAY).validate([rec], {page.url: page})
    assert kept[0]["release_date"] is None and report["values_removed_not_a_date"] == 1
