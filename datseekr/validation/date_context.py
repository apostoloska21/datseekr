"""Is a date on the page really a release date? Checks the words around it, without the LLM.

"Pre-orders open February 3, with sales from February 14": February 3 is a pre-order date.
"From August 13 the Galaxy S23 is on promotion at R12 999": a promotion start, not a release.
"The feature, available from September 16, requires iOS 18": a software date, not a product's.

A small model (qwen3:4b) copies such dates into `release_date`. Only the clause that holds the date
is judged when a sentence holds several dates (the text between two commas, semicolons, table
cells or "and"/"with"...), so "Pre-orders open February 3, with sales from February 14" keeps
February 14; a sentence with one date is judged as a whole. The check applies only
to release / launch / availability date columns, and it can only blank a value, never add one.
"""

from __future__ import annotations

import re

from .dates import MONTHS, ParsedDate, month_day, parse_date

# Columns whose date means "on sale to the public": release_date, launch_date, availability_date...
RELEASE_FIELD = re.compile(r"releas|launch|availab|on_?sale|ship|in_?stores|commercial", re.I)

CONTEXT_RULES: dict[str, re.Pattern] = {
    "preorder": re.compile(
        r"\bpre[-\s]?(?:orders?|ordered|ordering|book(?:s|ed|ing|ings)?|sales?|registrations?)\b"
        r"|\breservations?\b", re.I),
    "promotion": re.compile(
        r"\bpromo(?:s|tions?|tional)?\b|\bdiscount(?:s|ed)?\b|\bprice (?:cut|drop|reduction)s?\b"
        r"|\breduced (?:price|to)\b|\bspecial offers?\b|\bsale price\b|\bflash sale\b|\bclearance\b"
        r"|\bblack friday\b|\bcyber monday\b|\bcash ?back\b|\d\s?% off\b|\bvouchers?\b|\bcoupons?\b", re.I),
    "software": re.compile(
        r"\brequires? (?:the latest |at least )?(?:ios|ipados|watchos|macos|android|one ?ui|miui|hyperos|"
        r"harmonyos|firmware|software|an? (?:software |firmware )?update)\b"
        r"|\b(?:software|firmware|ota|system|security) updates?\b|\bupdates? (?:rolls?|rolling|rolled) out\b",
        re.I),
    "not_released": re.compile(
        r"\b(?:expected|rumou?red|coming soon|tba|tbd|to be announced|cancell?ed|not (?:yet )?released)\b", re.I),
}

# Clause boundaries: punctuation that ends a statement, table cells and lines, and joining words.
_BOUNDARY = re.compile(r"[;!?|\n•]|\.(?=\s|$)|,(?!\d)|\s(?:and|but|while|whereas|with|whilst)\s"
                       r"|\s[-–—]\s", re.I)
_SENTENCE_END = re.compile(r"[!?\n|]|\.(?=\s+[A-Z(\"'])|\.$")


def is_release_field(name: str) -> bool:
    return bool(RELEASE_FIELD.search(name or ""))


def _month_names(month: int) -> str:
    return "|".join(sorted((k for k, m in MONTHS.items() if m == month), key=len, reverse=True))


def _date_patterns(value: str) -> list[re.Pattern]:
    """Ways a page may write this date, most specific first."""
    parsed: ParsedDate | None = parse_date(value)
    md = month_day(value)
    pats: list[str] = []
    if parsed and parsed.precision == "day":
        y, mo, d = parsed.earliest.year, parsed.earliest.month, parsed.earliest.day
        md = (mo, d)
        pats += [rf"{y}-0?{mo}-0?{d}\b", rf"\b0?{d}[/.]0?{mo}[/.]{y}", rf"\b0?{mo}/0?{d}/{y}",
                 rf"\b{y},?\s+(?:{_month_names(mo)})\.?\s+0?{d}\b"]
    if md:
        mo, d = md
        names = _month_names(mo)
        pats += [rf"\b(?:{names})\.?\s+0?{d}(?:st|nd|rd|th)?\b", rf"\b0?{d}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{names})\b"]
    elif parsed and parsed.precision == "month":
        y, mo = parsed.earliest.year, parsed.earliest.month
        pats += [rf"\b(?:{_month_names(mo)})\.?,?\s+{y}\b", rf"\b{y}[-/]0?{mo}\b"]
    raw = " ".join(value.split())
    if raw:
        pats.append(r"\s+".join(re.escape(w) for w in raw.split()))
    return [re.compile(p, re.I) for p in pats]


_ANY_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_ANY_DATE = re.compile(rf"\b{_ANY_MONTH}\s+\d{{1,2}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_ANY_MONTH}"
                       rf"|\b(?:19|20)\d{{2}}-\d{{1,2}}-\d{{1,2}}\b|\b\d{{1,2}}[/.]\d{{1,2}}[/.](?:19|20)\d{{2}}\b", re.I)


def count_dates(text: str) -> int:
    return len(_ANY_DATE.findall(text))


def find_date(text: str, value: str) -> re.Match | None:
    for pat in _date_patterns(value):
        m = pat.search(text)
        if m:
            return m
    return None


def clause_around(text: str, start: int, end: int) -> str:
    """The part of `text` between the boundaries just before `start` and just after `end`."""
    lo = 0
    for b in _BOUNDARY.finditer(text):
        if b.end() > start:
            break
        lo = b.end()
    nxt = _BOUNDARY.search(text, end)
    hi = nxt.start() if nxt else len(text)
    return text[lo:hi]


def sentence_on_page(evidence: str, page_text: str) -> str | None:
    """The page's own sentence (or table row) that holds the evidence quote, so that a short quote
    ('available from 3 February') is read with the words around it ('Pre-orders: ...')."""
    words = re.findall(r"\w+", evidence or "")[:30]
    if not words:
        return None
    m = re.search(r"[\W_]+".join(re.escape(w) for w in words), page_text, re.I)
    if not m:
        return None
    lo = max(0, m.start() - 600)
    window = page_text[lo:m.start() + 3]  # a little past the start: "." needs to see the next word
    ends = [b.end() for b in _SENTENCE_END.finditer(window) if lo + b.end() <= m.start()]
    lo = lo + ends[-1] if ends else lo
    nxt = _SENTENCE_END.search(page_text, m.end())
    hi = nxt.start() if nxt and nxt.start() - m.end() < 600 else min(len(page_text), m.end() + 600)
    return page_text[lo:hi]


def date_context_problem(value: str, evidence: str, page_text: str = "") -> str | None:
    """'preorder' / 'promotion' / 'software' / 'not_released' when the clause that holds this date says
    so; None when the date reads as a release (or cannot be found: then nothing is removed)."""
    if not value:
        return None
    for text in (sentence_on_page(evidence, page_text) if page_text else None, evidence):
        if not text:
            continue
        m = find_date(text, value)
        if m is None:
            continue
        # One date in the sentence: every word in it is about that date. Several dates: only the
        # clause that holds this one ("Pre-orders open 3 Feb, with sales from 14 Feb").
        clause = clause_around(text, m.start(), m.end()) if count_dates(text) > 1 else text
        for reason, rule in CONTEXT_RULES.items():
            if rule.search(clause):
                return reason
        return None
    return None
