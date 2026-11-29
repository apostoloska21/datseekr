"""ResearchEngine: the ONE shared search -> rank -> scrape -> extract -> validate pipeline.

Both research modes drive this same engine; they only differ in how they plan and when they stop.
"""

from __future__ import annotations

import logging
import time
from datetime import date

from ..discovery.search import SearchBackend
from ..discovery.source_ranker import SourceRanker
from ..schemas.models import Page, ResearchPlan, Source, utcnow
from ..scraping.crawler import BaseFetcher, FetchBlocked
from ..scraping.extractor import Extractor
from ..validation.deduplication import merge_records
from ..validation.validator import Validator

log = logging.getLogger("datseekr")


class ResearchEngine:
    def __init__(self, *, search: SearchBackend, fetcher: BaseFetcher, extractor: Extractor,
                 ranker: SourceRanker | None = None, results_per_query: int = 10, strict: bool = True,
                 today: date | None = None, deadline: float | None = None):
        self.search = search
        self.fetcher = fetcher
        self.extractor = extractor
        self.ranker = ranker or SourceRanker()
        self.results_per_query = results_per_query
        self.strict = strict
        self.today = today
        self.deadline = deadline  # time.monotonic() value; None = no time limit
        # run state
        self.sources: dict[str, Source] = {}
        self.pages: dict[str, Page] = {}
        self.raw_records: list[dict] = []
        self.queries_done: list[str] = []
        self.validation_report: dict = {}
        self.rows: list[dict] = []

    def deadline_passed(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    async def discover(self, queries: list[str], plan: ResearchPlan, limit: int, iteration: int = 0) -> list[Source]:
        hits = []
        for q in queries:
            if q in self.queries_done:
                continue
            self.queries_done.append(q)
            found = await self.search.asearch(q, self.results_per_query)
            log.info("search %r -> %d results", q, len(found))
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
        for src in sources:
            page = self.pages.get(src.url)
            if page is None:
                continue
            if self.deadline_passed():
                src.status, src.error = "skipped", "time limit reached before extraction"
                continue
            records = await self.extractor.aextract(page, plan)
            src.records_found = len(records)
            self.raw_records.extend(records)
            found += len(records)
            log.info("extracted %d records from %s", len(records), src.url)
        return found

    def consolidate(self, plan: ResearchPlan) -> list[dict]:
        validator = Validator(plan, strict=self.strict, today=self.today)
        kept, report = validator.validate(self.raw_records, self.pages)
        self.validation_report = report
        self.rows = merge_records(kept, plan)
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
