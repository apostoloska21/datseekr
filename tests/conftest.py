"""Offline fakes: no network, no Ollama. They let us test the real pipeline end to end."""

from __future__ import annotations

import json
import re
from datetime import date

import pytest

from datseekr.discovery.search import SearchBackend
from datseekr.llm.base import BaseLLM
from datseekr.schemas.models import Page, SearchResult
from datseekr.scraping.crawler import BaseFetcher, FetchError

TODAY = date(2026, 11, 29)

PAGES = {
    "https://example-phones.com/samsung-2020-2026": (
        "Samsung phones by release",
        "Samsung release history table\n"
        "Model | Announced | Released | Market\n"
        "Galaxy S21 | 2021, January 14 | 2021, January 29 | South Korea\n"
        "Galaxy S24 | 2024, January 17 | 2024, January 31 | Worldwide\n"
        "Galaxy S27 | 2026, October 20 | Exp. release 2026, December | Worldwide\n"
        + "Filler text about phones. " * 20,
    ),
    "https://example-phones.com/apple-iphone-history": (
        "iPhone history",
        "Apple iPhone launches.\n"
        "The iPhone 12 was announced on October 13, 2020 and released on October 23, 2020 in the United States.\n"
        "The iPhone 15 was announced on September 12, 2023 and released on September 22, 2023 in the United States.\n"
        "The original iPhone was released in 2007.\n" + "More context about Apple. " * 20,
    ),
    "https://en.wikipedia.org/wiki/Xiaomi_phones": (
        "List of Xiaomi phones",
        "Xiaomi smartphones\n"
        "Xiaomi 13 | announced 11 December 2022 | released 14 December 2022 | China\n"
        "Xiaomi 14 | announced 26 October 2023 | released 31 October 2023 | China\n"
        "Samsung Galaxy S21 | released 2021, January 29 | South Korea\n" + "Wiki filler. " * 30,
    ),
    "https://blog.example.com/google-pixel": (
        "Pixel timeline",
        "Google Pixel 5 was announced September 30, 2020 and went on sale October 15, 2020 in the United States.\n"
        "Also this year: Rockstar Games released GTA VI on May 26, 2026 worldwide.\n"
        + "Blog filler. " * 30,
    ),
}

SEARCH_INDEX = {
    "samsung": ["https://example-phones.com/samsung-2020-2026"],
    "apple": ["https://example-phones.com/apple-iphone-history"],
    "smartphone": ["https://example-phones.com/samsung-2020-2026", "https://example-phones.com/apple-iphone-history",
                   "https://www.youtube.com/watch?v=abc"],
    "xiaomi": ["https://en.wikipedia.org/wiki/Xiaomi_phones"],
    "google": ["https://blog.example.com/google-pixel"],
    "broken": ["https://down.example.com/page"],
}

# What a well-behaved extraction LLM would answer for each page (plus one hallucination).
EXTRACTIONS = {
    "samsung-2020-2026": [
        {"brand": "Samsung", "model": "Galaxy S21", "announcement_date": "2021, January 14",
         "release_date": "2021, January 29", "release_country": "South Korea",
         "evidence": "Galaxy S21 | 2021, January 14 | 2021, January 29 | South Korea"},
        {"brand": "Samsung", "model": "Galaxy S24", "announcement_date": "2024, January 17",
         "release_date": "2024, January 31", "release_country": "Worldwide",
         "evidence": "Galaxy S24 | 2024, January 17 | 2024, January 31 | Worldwide"},
        {"brand": "Samsung", "model": "Galaxy S27", "announcement_date": "2026, October 20",
         "release_date": "Exp. release 2026, December", "release_country": "Worldwide",
         "evidence": "Galaxy S27 | 2026, October 20 | Exp. release 2026, December | Worldwide"},
        # hallucinated: not on the page at all
        {"brand": "Samsung", "model": "Galaxy Z Fold 2", "announcement_date": "2020-09-01",
         "release_date": "2020-09-18", "release_country": "South Korea",
         "evidence": "Galaxy Z Fold 2 launched September 18 2020"},
    ],
    "apple-iphone-history": [
        {"brand": "Apple", "model": "iPhone 12", "announcement_date": "October 13, 2020",
         "release_date": "October 23, 2020", "release_country": "United States",
         "evidence": "The iPhone 12 was announced on October 13, 2020 and released on October 23, 2020 in the United States."},
        {"brand": "Apple", "model": "iPhone 15", "announcement_date": "September 12, 2023",
         "release_date": "September 22, 2023", "release_country": "Japan",  # country not on page -> removed
         "evidence": "The iPhone 15 was announced on September 12, 2023 and released on September 22, 2023 in the United States."},
        {"brand": "Apple", "model": "iPhone", "announcement_date": None, "release_date": "2007",
         "release_country": None, "evidence": "The original iPhone was released in 2007."},
    ],
    "Xiaomi_phones": [
        {"brand": "Xiaomi", "model": "Xiaomi 13", "announcement_date": "11 December 2022",
         "release_date": "14 December 2022", "release_country": "China",
         "evidence": "Xiaomi 13 | announced 11 December 2022 | released 14 December 2022 | China"},
        {"brand": "Xiaomi", "model": "Xiaomi 14", "announcement_date": "26 October 2023",
         "release_date": "31 October 2023", "release_country": "China",
         "evidence": "Xiaomi 14 | announced 26 October 2023 | released 31 October 2023 | China"},
        {"brand": "Samsung", "model": "Samsung Galaxy S21", "announcement_date": None,
         "release_date": "2021-01-29", "release_country": "South Korea",
         "evidence": "Samsung Galaxy S21 | released 2021, January 29 | South Korea"},
    ],
    "google-pixel": [
        {"brand": "Google", "model": "Pixel 5", "announcement_date": "September 30, 2020",
         "release_date": "October 15, 2020", "release_country": "United States",
         "evidence": "Google Pixel 5 was announced September 30, 2020 and went on sale October 15, 2020 in the United States."},
        # grounded on the page, but not a smartphone: only the topic check removes it
        {"brand": "Rockstar Games", "model": "GTA VI", "announcement_date": None,
         "release_date": "May 26, 2026", "release_country": "worldwide",
         "evidence": "Rockstar Games released GTA VI on May 26, 2026 worldwide."},
    ],
}

OFF_TOPIC = ("GTA VI", "GPT-6")

PLAN = {
    "intent": "Smartphones commercially released 2020-2026 with dates",
    "entity": "smartphone model",
    "fields": [
        {"name": "brand", "description": "manufacturer", "type": "string"},
        {"name": "model", "description": "model name", "type": "string"},
        {"name": "announcement_date", "description": "date announced", "type": "date"},
        {"name": "release_date", "description": "commercial release date", "type": "date"},
        {"name": "release_country", "description": "first market", "type": "string"},
    ],
    "key_fields": ["brand", "model"],
    "date_field": "release_date",
    "start_year": 2020, "end_year": 2026,
    "exclude_future": True,
    "coverage_field": "brand",
    "coverage_targets": ["Samsung", "Apple", "Xiaomi", "Google"],
    "preferred_domains": ["example-phones.com"],
    "search_queries": ["smartphone release dates 2020-2026 list", "samsung phones release dates"],
}


class FakeLLM(BaseLLM):
    name = "fake"

    def __init__(self, plan=PLAN, evaluations=None):
        super().__init__("fake-model")
        self.plan = plan
        self.evaluations = list(evaluations or [])
        self.calls: list[str] = []

    async def acomplete(self, prompt, *, system=None, json_schema=None):
        system = system or ""
        if "planning module" in system:
            self.calls.append("plan")
            return "<think>hmm</think>```json\n" + json.dumps(self.plan) + "\n```"
        if "evaluation module" in system:
            self.calls.append("evaluate")
            if self.evaluations:
                return json.dumps(self.evaluations.pop(0))
            return json.dumps({"sufficient": True, "reasoning": "looks complete", "missing": [], "new_queries": []})
        if "relevance classifier" in system:
            self.calls.append("relevance")
            items = re.findall(r"^(\d+)\. (.*)$", prompt, re.MULTILINE)
            return json.dumps({"items": [{"index": int(i), "match": not any(w in label for w in OFF_TOPIC)}
                                         for i, label in items]})
        if "extraction engine" in system:
            self.calls.append("extract")
            url = re.search(r"PAGE URL: (\S+)", prompt)[1]
            key = next((k for k in EXTRACTIONS if k in url), None)
            return json.dumps({"records": EXTRACTIONS.get(key, [])})
        raise AssertionError("unexpected prompt")


class FakeSearch(SearchBackend):
    name = "fake"

    def __init__(self):
        self.queries: list[str] = []

    async def asearch(self, query, max_results=10):
        self.queries.append(query)
        urls: list[str] = []
        for word, hits in SEARCH_INDEX.items():
            if word in query.lower():
                urls += [u for u in hits if u not in urls]
        return [SearchResult(url=u, title=PAGES.get(u, ("", ""))[0], snippet="release dates list", query=query, rank=i)
                for i, u in enumerate(urls[:max_results])]


class FakeFetcher(BaseFetcher):
    name = "fake"

    def __init__(self):
        super().__init__(concurrency=3)
        self.fetched: list[str] = []

    async def afetch(self, url):
        self.fetched.append(url)
        if url not in PAGES:
            raise FetchError("HTTP 503")
        title, text = PAGES[url]
        return Page(url=url, title=title, text=text)


@pytest.fixture(autouse=True)
def _run_in_tmp(tmp_path, monkeypatch):
    """Runs autosave into ./output; keep that inside a temp folder during tests."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def fakes():
    return FakeLLM(), FakeSearch(), FakeFetcher()
