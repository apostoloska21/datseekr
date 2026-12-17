"""Grounding and sanity checks. This is what guarantees answers come from the web, not the LLM.

Every extracted record must quote evidence that really appears on the scraped page, and every
value must be findable in that page. Values the LLM "remembered" are removed.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from datetime import date

from ..schemas.models import Page, ResearchPlan
from .date_context import date_context_problem, is_release_field
from .dates import MONTHS, NOT_RELEASED, month_day, parse_date, year_from_published

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


_PLUS = re.compile(r"\s*\+")


def norm(text: str | None) -> str:
    """Lowercase words and numbers only. '+' is kept as the word 'plus': 'Galaxy S23+' and
    'Galaxy S23' are two phones ('Galaxy S23 Plus' is the same one as 'Galaxy S23+')."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _PLUS.sub(" plus ", text)
    return " " + _NON_ALNUM.sub(" ", text).strip() + " "


def _tokens(text: str) -> list[str]:
    return norm(text).split()


_SHORT_NUMBER = re.compile(r"^[^\w]*[\d][\d.,:/%]*\s*[a-z%]{0,4}[^\w]*$", re.I)


_LINK_FIELD = re.compile(r"(url|link|website|homepage|web_site|site)$", re.I)
_URL = re.compile(r"^(https?://)?(www\.)?[\w-]+(\.[\w-]+)*\.[a-z]{2,}(:\d+)?([/?#]\S*)?$", re.I)


def looks_like_url(value: str | None) -> bool:
    """'https://siemens.co.za', 'vodacom.co.za/about' -> True; 'siemens.', 'Visit site' -> False."""
    return bool(value) and bool(_URL.match(str(value).strip()))


def short_number(value: str | None) -> bool:
    """'2003', '8.5', '94%', '2:07:12', '120 min': short enough to appear on a page by chance."""
    return bool(value) and len(str(value).strip()) <= 10 and bool(_SHORT_NUMBER.match(str(value).strip()))


def entity_noun(entity: str) -> str:
    """'sims4 mod' -> 'mod', 'quantum computing company' -> 'company'."""
    words = _tokens(entity)
    return words[-1] if words else ""


def _plural(noun: str) -> set[str]:
    if not noun:
        return set()
    if noun.endswith("y") and len(noun) > 2 and noun[-2] not in "aeiou":
        return {noun[:-1] + "ies"}
    if noun.endswith(("s", "x", "ch", "sh")):
        return {noun + "es"}
    return {noun + "s"}


_PLACE_ENTITY = re.compile(r"(country|countries|nation|region|city|cities|state|place|destination|"
                           r"location|market|territor)", re.I)


def is_place_name(name: str | None) -> bool:
    """The whole name is a country or region ('Luxembourg', 'Europe')."""
    from .regions import canonical_country, expand_region
    return bool(name) and (canonical_country(name) is not None or expand_region(name) is not None)


def is_category_name(name: str | None, entity: str) -> bool:
    """A name that ends with the plural of what one row is ('Build Mode Mods' for a mod) names a group."""
    words = _tokens(name or "")
    return len(words) >= 2 and words[-1] in _plural(entity_noun(entity))


class Validator:
    """strict=True (default): drop rows whose evidence is not on the page and blank values not on the
    page. strict=False: keep them, with verified=False."""

    def __init__(self, plan: ResearchPlan, *, strict: bool = True, today: date | None = None,
                 min_evidence_overlap: float = 0.8):
        self.plan = plan
        self.strict = strict
        self.today = today or date.today()
        self.min_overlap = min_evidence_overlap
        self._page_norm: dict[str, str] = {}
        self._page_tokens: dict[str, set[str]] = {}

    def _page(self, page: Page) -> tuple[str, set[str]]:
        if page.url not in self._page_norm:
            n = norm(page.text)
            self._page_norm[page.url] = n
            self._page_tokens[page.url] = set(n.split())
        return self._page_norm[page.url], self._page_tokens[page.url]

    def evidence_grounded(self, evidence: str, page: Page) -> bool:
        if not evidence:
            return False
        page_norm, page_tokens = self._page(page)
        ev = norm(evidence)
        if ev.strip() and ev in page_norm:
            return True
        toks = ev.split()
        return bool(toks) and sum(t in page_tokens for t in toks) / len(toks) >= self.min_overlap

    def _is_link_field(self, name: str) -> bool:
        spec = self.plan.field(name)
        return (spec is not None and spec.type == "url") or bool(_LINK_FIELD.search(name))

    def near_name(self, v: str, name: str | None, page: Page, window: int = 250) -> bool:
        """Is the normalised value within `window` characters of this row's name on the page?"""
        page_norm, _ = self._page(page)
        n = norm(name)
        if not n.strip():
            return False
        start = page_norm.find(n)
        while start != -1:
            lo, hi = max(0, start - window), start + len(n) + window
            if v in page_norm[lo:hi]:
                return True
            start = page_norm.find(n, start + 1)
        return False

    def value_grounded(self, value: str, evidence: str, page: Page, is_date: bool,
                       name: str | None = None) -> bool:
        page_norm, page_tokens = self._page(page)
        v = norm(value)
        if short_number(value):
            # "Home Alone 2003": 2003 was on the page, but for another film. A short number (year,
            # score, time) must be in the quote or next to this row's name, not just anywhere.
            return v in norm(evidence) or self.near_name(v, name, page)
        if v.strip() and v in page_norm:
            return True
        toks = v.split()
        if toks and all(t in page_tokens for t in toks):
            return True
        if is_date:
            parsed = parse_date(value)
            # LLM reformatted the date: accept if the year and month are both in the evidence.
            if parsed:
                ev = norm(evidence)
                if f" {parsed.earliest.year} " not in ev:
                    # "Starting August 13" written as "2024-08-13": the year must be the one the
                    # page's own publish date gives, and month and day must be in the quote.
                    return self._year_from_page(parsed, evidence, page)
                if parsed.precision in {"day", "month"}:
                    month_names = [k for k, m in MONTHS.items() if m == parsed.earliest.month]
                    return any(f" {name} " in ev for name in month_names) or f" {parsed.earliest.month:02d} " in ev
                return True
        return False

    @staticmethod
    def _year_from_page(parsed, evidence: str, page: Page) -> bool:
        if page.published is None or parsed.precision != "day":
            return False
        d = parsed.earliest
        md = month_day(evidence)
        if md != (d.month, d.day):
            return False
        inferred = year_from_published(d.month, d.day, page.published)
        return inferred is not None and inferred.earliest == d

    def validate(self, records: list[dict], pages: dict[str, Page]) -> tuple[list[dict], dict]:
        report: Counter = Counter()
        kept: list[dict] = []
        date_fields = {f.name for f in self.plan.fields if f.type == "date"}
        release_fields = {n for n in date_fields if is_release_field(n)}
        key_fields = self.plan.key_fields or self.plan.field_names[:1]
        for rec in records:
            report["raw"] += 1
            page = pages.get(rec.get("source_url", ""))
            if page is None:
                report["dropped_no_page"] += 1
                continue
            evidence = rec.get("evidence") or ""
            out = dict(rec)
            out["verified"] = True
            if not self.evidence_grounded(evidence, page):
                if self.strict:
                    report["dropped_ungrounded_evidence"] += 1
                    continue
                out["verified"] = False  # strict=False: keep, but flag as unverified
                report["kept_unverified"] += 1
            for name in self.plan.field_names:
                value = out.get(name)
                # 'siemens.' as a website (companydata.com shows a shortened link): not an address.
                if value and self._is_link_field(name) and not looks_like_url(value):
                    out[name] = None
                    report["values_removed_not_a_link"] += 1
                    continue
                if value and not self.value_grounded(value, evidence, page, name in date_fields,
                                                     name=out.get(key_fields[-1])):
                    if self.strict:
                        out[name] = None
                        report["values_removed_not_on_page"] += 1
                    elif out["verified"]:
                        out["verified"] = False
                        report["kept_unverified"] += 1
            if not all(out.get(k) for k in key_fields):
                report["dropped_missing_key"] += 1
                continue
            # brand="AEG", model="AEG": a list of groups (brands, venues...), not of items.
            if len(key_fields) > 1 and len({norm(out[k]) for k in key_fields}) == 1:
                report["dropped_key_repeated"] += 1
                continue
            # "Career Mods", "CAS Mods" on a page of Sims mods: a category heading, not one item.
            if is_category_name(out[key_fields[-1]], self.plan.entity):
                report["dropped_category_heading"] += 1
                continue
            # "Luxembourg", "Switzerland" as electric cars: rows from a sales-by-country table.
            if is_place_name(out[key_fields[-1]]) and not _PLACE_ENTITY.search(self.plan.entity):
                report["dropped_place_name"] += 1
                continue
            # Dates: reject "expected/coming soon", normalise, apply range and future rules.
            reject = None
            for name in date_fields:
                raw = out.get(name)
                if not raw:
                    continue
                if name == self.plan.date_field and self.plan.exclude_future and NOT_RELEASED.search(raw):
                    reject = "dropped_not_yet_released"
                    break
                # "Pre-orders open February 3", "on promotion from August 13", "requires iOS 18":
                # the words around the date say it is not when the item went on sale.
                if name in release_fields:
                    problem = date_context_problem(raw, evidence, page.text)
                    if problem:
                        out[name] = None
                        report[f"values_removed_date_{problem}"] += 1
                        continue
                parsed = parse_date(raw)
                if parsed is None:
                    # "Starting August 13": the year comes from the page's own publish date.
                    md = month_day(raw)
                    if md and page.published is not None:
                        parsed = year_from_published(*md, page.published)
                        if parsed:
                            report["values_year_from_publish_date"] += 1
                if parsed is None:
                    # "March 11" on a page without a publish date, or free text: not a usable date
                    out[name] = None
                    report["values_removed_not_a_date"] += 1
                    continue
                out[name] = parsed.iso
                if name != self.plan.date_field or not parsed:
                    continue
                if self.plan.date_range:
                    lo, hi = self.plan.date_range
                    if not lo <= parsed.earliest.year <= hi:
                        reject = "dropped_out_of_date_range"
                        break
                if self.plan.exclude_future and parsed.earliest > self.today:
                    reject = "dropped_future_date"
                    break
            if reject:
                report[reject] += 1
                continue
            if self.plan.date_field and self.plan.exclude_future and not out.get(self.plan.date_field):
                report["kept_without_date"] += 1
            report["kept"] += 1
            kept.append(out)
        self._blank_boilerplate(kept, key_fields, report)
        return kept, dict(report)

    def _blank_boilerplate(self, rows: list[dict], key_fields: list[str], report: Counter, min_rows: int = 5) -> None:
        """'The table shows 25 of the 322 telecom companies…' as the description of 13 companies: a
        sentence about the page, not about each row. Blanked when one page gives the same value to
        `min_rows`+ different items and the value does not name the item."""
        name_key = key_fields[-1]
        for field in self.plan.field_names:
            if field in key_fields or (self.plan.field(field) and self.plan.field(field).type != "string"):
                continue
            seen: dict[tuple[str, str], set[str]] = {}
            for r in rows:
                v = r.get(field)
                if isinstance(v, str) and len(v) > 40:
                    seen.setdefault((r.get("source_url", ""), v), set()).add(norm(r.get(name_key)))
            boiler = {k for k, names in seen.items() if len(names) >= min_rows}
            for r in rows:
                v = r.get(field)
                if (r.get("source_url", ""), v) in boiler and norm(r.get(name_key)).strip() not in norm(v):
                    r[field] = None
                    report["values_removed_page_boilerplate"] += 1

