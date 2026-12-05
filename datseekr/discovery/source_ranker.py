"""Turn raw search hits into a ranked, de-duplicated list of sources worth scraping."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ..schemas.models import ResearchPlan, SearchResult, Source

# Sites that are rarely scrapable as text or are mostly video/social.
DEFAULT_BLOCKED = {
    "youtube.com", "youtu.be", "facebook.com", "instagram.com", "tiktok.com", "pinterest.com",
    "twitter.com", "x.com", "linkedin.com", "quora.com",
}
SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".zip", ".mp4", ".mp3", ".doc", ".docx", ".xls", ".xlsx")
REFERENCE_DOMAINS = {"wikipedia.org": 0.6}
# Search-ad redirects (e.g. bing.com/aclick?...): adverts, not pages with data.
_AD_REDIRECT = re.compile(r"^https?://(?:www\.)?(?:bing\.com/aclick|duckduckgo\.com/y\.js|"
                          r"(?:[\w-]+\.)*googleadservices\.com/|(?:[\w-]+\.)*doubleclick\.net/)", re.I)
_TRACKING = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|ref_)")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "and", "for", "from", "with", "find", "of", "to", "in", "a", "an", "between", "extract", "date", "dates"}


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not _TRACKING.match(k)])
    netloc = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower() or "https", netloc, path, query, ""))


def domain_of(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def _domain_match(domain: str, candidates) -> str | None:
    for c in candidates:
        c = c.lower().removeprefix("www.")
        if domain == c or domain.endswith("." + c):
            return c
    return None


class SourceRanker:
    def __init__(self, preferred_domains: list[str] | None = None, blocked_domains: list[str] | None = None,
                 max_per_domain: int = 6):
        self.preferred = list(preferred_domains or [])
        self.blocked = DEFAULT_BLOCKED | set(blocked_domains or [])
        self.max_per_domain = max_per_domain

    def _terms(self, plan: ResearchPlan) -> set[str]:
        text = " ".join([plan.entity, plan.intent, *plan.field_names, *plan.coverage_targets])
        return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}

    def score(self, hit: SearchResult, plan: ResearchPlan) -> float:
        domain = domain_of(hit.url)
        score = 1.0 / (1 + hit.rank)  # search engine position
        if _domain_match(domain, self.preferred + plan.preferred_domains):
            score += 1.0
        ref = _domain_match(domain, REFERENCE_DOMAINS)
        if ref:
            score += REFERENCE_DOMAINS[ref]
        text = f"{hit.title} {hit.snippet}".lower()
        words = set(_WORD.findall(text))
        terms = self._terms(plan)
        if terms:
            score += len(words & terms) / len(terms)
        if plan.date_range:
            years = {str(y) for y in range(plan.date_range[0], plan.date_range[1] + 1)}
            score += 0.15 * min(len(words & years), 3)
        if re.search(r"\b(list|lists|table|timeline|release dates?|all)\b", text):
            score += 0.3
        return round(score, 4)

    def rank(self, hits: list[SearchResult], plan: ResearchPlan, seen: set[str] | None = None,
             limit: int | None = None, iteration: int = 0) -> list[Source]:
        seen = seen or set()
        best: dict[str, Source] = {}
        for hit in hits:
            if not hit.url.startswith(("http://", "https://")) or _AD_REDIRECT.match(hit.url):
                continue
            url = normalize_url(hit.url)
            if url in seen or urlsplit(url).path.lower().endswith(SKIP_EXTENSIONS):
                continue
            if _domain_match(domain_of(url), self.blocked):
                continue
            s = self.score(hit, plan)
            if url not in best or s > best[url].score:
                best[url] = Source(url=url, title=hit.title, snippet=hit.snippet, query=hit.query, score=s,
                                   iteration=iteration)
        ranked = sorted(best.values(), key=lambda s: s.score, reverse=True)
        per_domain: dict[str, int] = {}
        out: list[Source] = []
        for src in ranked:
            d = domain_of(src.url)
            if per_domain.get(d, 0) >= self.max_per_domain:
                continue
            per_domain[d] = per_domain.get(d, 0) + 1
            out.append(src)
            if limit is not None and len(out) >= limit:
                break
        return out
