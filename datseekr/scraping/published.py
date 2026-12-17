"""The date a page says it was published (meta tags, JSON-LD, or a dated URL).

Used only to complete dates that a page writes without a year ("Starting August 13"): the year is
taken from the page's own publish date, never guessed by the model.
"""

from __future__ import annotations

import re
from datetime import date

# <meta property="article:published_time" content="2024-08-05T10:00:00+02:00"> and friends
_META_NAMES = ("article:published_time", "og:published_time", "datepublished", "date_published",
               "publishdate", "publish_date", "publish-date", "pubdate", "dc.date.issued", "dc.date",
               "dcterms.created", "sailthru.date", "parsely-pub-date", "article.published", "date")
_META = re.compile(r"<meta\b[^>]*>", re.I)
_ATTR = re.compile(r"""\b(property|name|itemprop|content|datetime)\s*=\s*(["'])(.*?)\2""", re.I | re.S)
_JSONLD = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')
_TIME_PUB = re.compile(r"<time\b[^>]*(?:itemprop\s*=\s*[\"']datePublished[\"']|\bpubdate\b)[^>]*>", re.I)
_ISO = re.compile(r"((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})")
_URL_DATE = re.compile(r"/((?:19|20)\d{2})[/-](\d{1,2})(?:[/-](\d{1,2}))?(?:/|-|$)")


def _iso(value: str | None) -> date | None:
    m = _ISO.search(value or "")
    if not m:
        return None
    try:
        return date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None


def published_date(html: str | None, url: str = "") -> date | None:
    """'2024-08-05' from the page's meta tags; else '/2024/08/05/' from its address; else None."""
    if html:
        head = html[:300_000]
        for tag in _META.findall(head):
            attrs = {k.lower(): v for k, _, v in _ATTR.findall(tag)}
            key = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
            if key in _META_NAMES:
                found = _iso(attrs.get("content"))
                if found:
                    return found
        m = _JSONLD.search(head)
        if m and _iso(m[1]):
            return _iso(m[1])
        m = _TIME_PUB.search(head)
        if m:
            attrs = {k.lower(): v for k, _, v in _ATTR.findall(m[0])}
            if _iso(attrs.get("datetime")):
                return _iso(attrs.get("datetime"))
    m = _URL_DATE.search(re.sub(r"^https?://[^/]+", "", url or ""))
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3] or 1))
        except ValueError:
            return None
    return None
