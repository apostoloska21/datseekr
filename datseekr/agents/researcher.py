"""ResearchEngine: the ONE shared search -> rank -> scrape -> extract -> validate pipeline.

Both research modes drive this same engine; they only differ in how they plan and when they stop.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import date

from ..discovery.search import SearchBackend
from ..discovery.source_ranker import SourceRanker
from ..schemas.models import Page, ResearchPlan, Source, utcnow
from ..scraping.crawler import BaseFetcher, FetchBlocked
from ..scraping.extractor import Extractor
from ..validation.deduplication import merge_records
from ..validation.filters import apply_filters, page_context
from ..validation.filters import per_source as filter_per_source
from ..validation.relevance import RelevanceFilter
from ..validation.validator import Validator
from .planner import core_topic

log = logging.getLogger("datseekr")


def shorten_query(query: str, max_words: int = 6) -> str | None:
    """'Find smartphones commercially released ... 2021' -> 'smartphones commercially released 2021'.
    Returns None when the query is already short."""
    years = re.findall(r"\b(?:19|20)\d{2}\b", query)
    topic = core_topic(query, max_words=max_words)
    short = " ".join([topic, *dict.fromkeys(years[-1:])]).strip()
    if not short or short.lower() == query.strip().lower() or len(short.split()) >= len(query.split()):
        return None
    return short


class ResearchEngine:
    def __init__(self, *, search: SearchBackend, fetcher: BaseFetcher, extractor: Extractor,
                 ranker: SourceRanker | None = None, results_per_query: int = 10, strict: bool = True,
                 today: date | None = None, deadline: float | None = None,
                 relevance: RelevanceFilter | None = None):
        self.search = search
        self.fetcher = fetcher
        self.extractor = extractor
        self.ranker = ranker or SourceRanker()
        self.results_per_query = results_per_query
        self.strict = strict
        self.today = today
        self.deadline = deadline  # time.time() (wall clock) value; None = no time limit
        self.extractor.deadline = deadline
        self.relevance = relevance  # optional topic check; it can only drop rows
        # run state
        self.sources: dict[str, Source] = {}
        self.pages: dict[str, Page] = {}
        self.raw_records: list[dict] = []
        self.off_topic: list[dict] = []
        self.queries_done: list[str] = []
        self.validation_report: dict = {}
        self.rows: list[dict] = []

    def deadline_passed(self) -> bool:
        return self.deadline is not None and time.time() >= self.deadline

    async def discover(self, queries: list[str], plan: ResearchPlan, limit: int, iteration: int = 0) -> list[Source]:
        hits = []
        for q in queries:
            if q in self.queries_done:
                continue
            self.queries_done.append(q)
            found = await self.search.asearch(q, self.results_per_query)
            log.info("search %r -> %d results", q, len(found))
            if not found:
                # Long or over-specific queries often return nothing: retry once with a short version.
                short = shorten_query(q)
                if short and short not in self.queries_done:
                    self.queries_done.append(short)
                    found = await self.search.asearch(short, self.results_per_query)
                    log.info("search %r (shortened) -> %d results", short, len(found))
            hits.extend(found)
        ranked = self.ranker.rank(hits, plan, seen=set(self.sources), limit=limit, iteration=iteration)
        for src in ranked:
            self.sources[src.url] = src
        return ranked

    async def scrape_and_extract(self, sources: list[Source], plan: ResearchPlan) -> int:
        """Fetch pages and extract raw records. Returns number of raw records found."""
        fetched = await self.fetcher.afetch_many([s.url for s in sources])
        found = 0
        for src in sources:
            result = fetched.get(src.url)
            src.fetched_at = utcnow()
            if isinstance(result, Page):
                src.status = "ok"
                self.pages[src.url] = result
                if result.title and not src.title:
                    src.title = result.title
            else:
                src.status = "blocked" if isinstance(result, FetchBlocked) else "failed"
                src.error = str(result)
                log.info("fetch %s: %s", src.status, src.url)
        async def _one(src: Source) -> int:
            page = self.pages[src.url]
            if self.deadline_passed():
                src.status, src.error = "skipped", "time limit reached before extraction"
                return 0
            records = await self.extractor.aextract(page, plan)
            if self.relevance is not None and records:
                records, dropped = await self.relevance.afilter(records, plan)
                self.off_topic.extend(dropped)
            src.records_found = len(records)
            self.raw_records.extend(records)
            log.info("extracted %d records from %s", len(records), src.url)
            return len(records)

        # Pages are read concurrently; the extractor's semaphore limits parallel LLM calls.
        counts = await asyncio.gather(*(_one(s) for s in sources if s.url in self.pages))
        found += sum(counts)
        return found

    def consolidate(self, plan: ResearchPlan) -> list[dict]:
        validator = Validator(plan, strict=self.strict, today=self.today)
        kept, report = validator.validate(self.raw_records, self.pages)
        if self.off_topic:
            report["raw"] = report.get("raw", 0) + len(self.off_topic)
            report["dropped_off_topic"] = len(self.off_topic)
        contexts = {u: page_context(p.title, u) for u, p in self.pages.items()}
        if filter_per_source(plan):
            # Each page proves the place for its own date; then rows from several pages are merged.
            kept, filter_report = apply_filters(kept, plan, strict=self.strict, contexts=contexts)
            rows = merge_records(kept, plan)
        else:
            rows = merge_records(kept, plan)
            rows, filter_report = apply_filters(rows, plan, strict=self.strict, contexts=contexts)
        report.update(filter_report)
        self.validation_report = report
        self.rows = rows
        per_source: dict[str, int] = {}
        for row in self.rows:
            for url in row["sources"]:
                per_source[url] = per_source.get(url, 0) + 1
        for url, src in self.sources.items():
            src.records_kept = per_source.get(url, 0)
        return self.rows

    async def aclose(self) -> None:
        await self.fetcher.aclose()
        await self.search.aclose()
