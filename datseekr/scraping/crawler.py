"""Fetchers: download a URL and return readable text.

`HttpxFetcher` is light and fast (static HTML). `Crawl4AIFetcher` renders JavaScript with a real
browser. `AutoFetcher` (the default) uses httpx and retries empty or 403 pages with Crawl4AI when it
is installed (`pip install 'datseekr[browser]'`).
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from ..schemas.models import Page
from .extractor import html_to_text
from .published import published_date

log = logging.getLogger("datseekr")

# An honest, identifiable agent with a contact URL, as Wikipedia and robots policies ask for.
# Sites that refuse non-browser clients are retried with a real browser (Crawl4AI) when installed.
DEFAULT_USER_AGENT = "datseekr/0.1 (+https://github.com/apostoloska21/datseekr; open-source research tool)"


class FetchError(RuntimeError):
    pass


class FetchBlocked(FetchError):
    """robots.txt disallows this URL."""


class EmptyPage(FetchError):
    """The page downloaded but has almost no text (usually JavaScript-rendered)."""


class BaseFetcher(ABC):
    name = "base"

    def __init__(self, concurrency: int = 5):
        self.concurrency = concurrency

    @abstractmethod
    async def afetch(self, url: str) -> Page:
        """Fetch one URL or raise FetchError."""

    async def afetch_many(self, urls: list[str]) -> dict[str, Page | Exception]:
        sem = asyncio.Semaphore(self.concurrency)

        async def one(u: str):
            async with sem:
                try:
                    return u, await self.afetch(u)
                except Exception as exc:  # collected per URL, never fatal
                    return u, exc

        return dict(await asyncio.gather(*(one(u) for u in urls)))

    async def aclose(self) -> None:
        return None


class HttpxFetcher(BaseFetcher):
    name = "httpx"

    def __init__(self, *, timeout: float = 20.0, concurrency: int = 5, respect_robots: bool = True,
                 user_agent: str = DEFAULT_USER_AGENT, max_bytes: int = 5_000_000,
                 transport: httpx.AsyncBaseTransport | None = None):
        super().__init__(concurrency)
        self.timeout = timeout
        self.respect_robots = respect_robots
        self.user_agent = user_agent
        self.max_bytes = max_bytes
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._robots: dict[str, RobotFileParser | None] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True, transport=self._transport,
                headers={"User-Agent": self.user_agent, "Accept-Language": "en-US,en;q=0.9",
                         "Accept": "text/html,application/xhtml+xml;q=0.9,text/plain;q=0.8,*/*;q=0.5"},
            )
        return self._client

    async def _allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parts = urlsplit(url)
        root = f"{parts.scheme}://{parts.netloc}"
        if root not in self._robots:
            parser: RobotFileParser | None = None
            try:
                resp = await self._get_client().get(root + "/robots.txt", timeout=10)
                if resp.status_code == 200:
                    parser = RobotFileParser()
                    parser.parse(resp.text.splitlines())
            except httpx.HTTPError:
                parser = None
            self._robots[root] = parser
        parser = self._robots[root]
        return parser is None or parser.can_fetch(self.user_agent, url)

    async def afetch(self, url: str) -> Page:
        if not await self._allowed(url):
            raise FetchBlocked(f"robots.txt disallows {url}")
        try:
            resp = await self._get_client().get(url)
        except httpx.HTTPError as exc:
            raise FetchError(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code >= 400:
            raise FetchError(f"HTTP {resp.status_code}")
        ctype = resp.headers.get("content-type", "").lower()
        if ctype and not any(t in ctype for t in ("html", "text/plain", "xml")):
            raise FetchError(f"unsupported content-type {ctype}")
        html = resp.text[: self.max_bytes]
        title, text = html_to_text(html, url)
        if len(text.strip()) < 200:
            raise EmptyPage("page has almost no text (JavaScript-only?)")
        return Page(url=url, title=title, text=text, published=published_date(html, url))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class Crawl4AIFetcher(BaseFetcher):
    """Headless-browser fetching through Crawl4AI (handles JavaScript-heavy pages)."""

    name = "crawl4ai"

    def __init__(self, *, concurrency: int = 3, headless: bool = True):
        super().__init__(concurrency)
        try:
            import crawl4ai  # noqa: F401
        except ImportError as exc:
            raise ImportError("Crawl4AI is not installed. Run: pip install 'datseekr[browser]' "
                              "&& crawl4ai-setup") from exc
        self.headless = headless
        self._crawler = None

    async def _get_crawler(self):
        if self._crawler is None:
            from crawl4ai import AsyncWebCrawler, BrowserConfig

            self._crawler = AsyncWebCrawler(config=BrowserConfig(headless=self.headless))
            await self._crawler.__aenter__()
        return self._crawler

    async def afetch(self, url: str) -> Page:
        crawler = await self._get_crawler()
        result = await crawler.arun(url=url)
        if not getattr(result, "success", False):
            raise FetchError(getattr(result, "error_message", "crawl failed"))
        md = getattr(result, "markdown", "")
        text = getattr(md, "raw_markdown", None) or str(md or "")
        if len(text.strip()) < 200:
            raise FetchError("page has almost no text")
        meta = getattr(result, "metadata", None) or {}
        title = meta.get("title", "") or ""
        html = getattr(result, "html", "") or ""
        return Page(url=url, title=title, text=text, published=published_date(html, url))

    async def aclose(self) -> None:
        if self._crawler is not None:
            await self._crawler.__aexit__(None, None, None)
            self._crawler = None


class AutoFetcher(BaseFetcher):
    """httpx first; if a page is empty (JavaScript) or refuses plain HTTP clients (403),
    retry it with a real browser through Crawl4AI, when Crawl4AI is installed."""

    name = "auto"

    def __init__(self, *, primary: BaseFetcher | None = None, browser: BaseFetcher | None = None,
                 concurrency: int = 5, **httpx_options):
        super().__init__(concurrency)
        self.primary = primary or HttpxFetcher(concurrency=concurrency, **httpx_options)
        self._browser = browser
        self._browser_unavailable = False

    def _get_browser(self) -> BaseFetcher | None:
        if self._browser is None and not self._browser_unavailable:
            try:
                self._browser = Crawl4AIFetcher()
            except ImportError:
                self._browser_unavailable = True
                log.info("Crawl4AI not installed; JavaScript pages will be skipped")
        return self._browser

    async def afetch(self, url: str) -> Page:
        try:
            return await self.primary.afetch(url)
        except FetchBlocked:
            raise  # robots.txt says no: a browser must not bypass it
        except FetchError as exc:
            if not (isinstance(exc, EmptyPage) or "HTTP 403" in str(exc)):
                raise
            browser = self._get_browser()
            if browser is None:
                raise
            log.info("retrying with browser: %s (%s)", url, exc)
            return await browser.afetch(url)

    async def aclose(self) -> None:
        await self.primary.aclose()
        if self._browser is not None:
            await self._browser.aclose()


def get_fetcher(fetcher: str | BaseFetcher = "auto", **options) -> BaseFetcher:
    if isinstance(fetcher, BaseFetcher):
        return fetcher
    name = fetcher.lower()
    if name == "auto":
        return AutoFetcher(**options)
    if name == "httpx":
        return HttpxFetcher(**options)
    if name in {"crawl4ai", "browser"}:
        return Crawl4AIFetcher(**options)
    raise ValueError(f"Unknown fetcher {fetcher!r}. Use 'auto', 'httpx', 'crawl4ai' or a BaseFetcher instance.")
