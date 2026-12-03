"""Search backends. All free / self-hostable; no API keys required by default."""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod

import httpx

from ..schemas.models import SearchResult

log = logging.getLogger("datseekr")


class SearchBackend(ABC):
    name = "base"

    @abstractmethod
    async def asearch(self, query: str, max_results: int = 10) -> list[SearchResult]:
        """Return results for one query. Must not raise on transient errors; return [] instead."""

    async def aclose(self) -> None:
        return None


class DuckDuckGoSearch(SearchBackend):
    """DuckDuckGo (and friends) through the `ddgs` package. Free, no key, rate-limited politely."""

    name = "duckduckgo"

    def __init__(self, region: str = "us-en", safesearch: str = "moderate", backend: str = "auto", delay: float = 1.5,
                 fallback_backend: str | None = "yahoo,brave,startpage"):
        self.region = region
        self.safesearch = safesearch
        self.backend = backend
        # backend="auto" sometimes answers "No results found" for queries that other engines answer
        # (seen on 4 of 6 queries on 2026-11-30); one retry with these engines fixes it. (ddgs 9 on macOS has no google backend.)
        self.fallback_backend = fallback_backend
        self.delay = delay
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def asearch(self, query: str, max_results: int = 10) -> list[SearchResult]:
        rows = await self._query(query, max_results, self.backend)
        if not rows and self.fallback_backend and self.fallback_backend != self.backend:
            rows = await self._query(query, max_results, self.fallback_backend)
            log.info("search %r: retried with %s -> %d results", query, self.fallback_backend, len(rows))
        return [
            SearchResult(url=r.get("href") or r.get("url", ""), title=r.get("title", ""), snippet=r.get("body", ""),
                         query=query, rank=i)
            for i, r in enumerate(rows)
            if r.get("href") or r.get("url")
        ]

    def _ddgs_text(self, query: str, max_results: int, backend: str) -> list[dict]:
        from ddgs import DDGS

        return DDGS().text(query, region=self.region, safesearch=self.safesearch, max_results=max_results,
                           backend=backend)

    async def _query(self, query: str, max_results: int, backend: str) -> list[dict]:
        async with self._lock:  # one query at a time, spaced out, to avoid rate limits
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                rows = await asyncio.to_thread(self._ddgs_text, query, max_results, backend)
            except Exception as exc:  # ddgs raises on "no results" and on rate limits
                log.warning("search failed for %r (%s): %s", query, backend, exc)
                rows = []
            finally:
                self._last = time.monotonic()
        return list(rows or [])


class SearxNGSearch(SearchBackend):
    """A self-hosted SearxNG instance (JSON format must be enabled in its settings)."""

    name = "searxng"

    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def asearch(self, query: str, max_results: int = 10) -> list[SearchResult]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(f"{self.base_url}/search", params={"q": query, "format": "json"})
                resp.raise_for_status()
                rows = resp.json().get("results", [])
        except Exception as exc:
            log.warning("searxng search failed for %r: %s", query, exc)
            return []
        return [
            SearchResult(url=r["url"], title=r.get("title", ""), snippet=r.get("content", ""), query=query, rank=i)
            for i, r in enumerate(rows[:max_results])
            if r.get("url")
        ]


class _KeyedSearch(SearchBackend):
    """Base for paid/free-tier APIs that need a key (read from argument or environment)."""

    env_var = ""

    def __init__(self, api_key: str | None = None, timeout: float = 20.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        import os

        self.api_key = api_key or os.environ.get(self.env_var)
        if not self.api_key:
            raise ValueError(f"{type(self).__name__} needs an API key: pass api_key=... or set {self.env_var}")
        self.timeout = timeout
        self._transport = transport

    async def _request(self, method: str, url: str, **kwargs) -> dict | None:
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                resp = await client.request(method, url, **kwargs)
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            log.warning("%s search failed: %s", self.name, exc)
            return None


class BraveSearch(_KeyedSearch):
    """Brave Search API (free tier available). Key: BRAVE_API_KEY."""

    name = "brave"
    env_var = "BRAVE_API_KEY"

    async def asearch(self, query: str, max_results: int = 10) -> list[SearchResult]:
        data = await self._request(
            "GET", "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": min(max_results, 20)},
            headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
        )
        rows = ((data or {}).get("web") or {}).get("results", [])
        return [SearchResult(url=r["url"], title=r.get("title", ""), snippet=r.get("description", ""), query=query,
                             rank=i) for i, r in enumerate(rows[:max_results]) if r.get("url")]


class TavilySearch(_KeyedSearch):
    """Tavily search API, built for AI agents (free tier available). Key: TAVILY_API_KEY."""

    name = "tavily"
    env_var = "TAVILY_API_KEY"

    async def asearch(self, query: str, max_results: int = 10) -> list[SearchResult]:
        data = await self._request(
            "POST", "https://api.tavily.com/search",
            json={"query": query, "max_results": min(max_results, 20)},
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        rows = (data or {}).get("results", [])
        return [SearchResult(url=r["url"], title=r.get("title", ""), snippet=r.get("content", ""), query=query,
                             rank=i) for i, r in enumerate(rows[:max_results]) if r.get("url")]


def get_search(search: str | SearchBackend = "duckduckgo", **options) -> SearchBackend:
    if isinstance(search, SearchBackend):
        return search
    name = search.lower()
    if name in {"duckduckgo", "ddg", "ddgs"}:
        return DuckDuckGoSearch(**options)
    if name == "searxng":
        return SearxNGSearch(**options)
    if name == "brave":
        return BraveSearch(**options)
    if name == "tavily":
        return TavilySearch(**options)
    raise ValueError(f"Unknown search backend {search!r}. Use 'duckduckgo', 'searxng', 'brave', 'tavily' "
                     "or a SearchBackend instance.")
