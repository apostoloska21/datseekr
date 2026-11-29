"""Parse the many ways web pages write dates into sortable ISO strings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_M = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
_D = r"(\d{1,2})(?:st|nd|rd|th)?"
_Y = r"((?:19|20)\d{2})"

NOT_RELEASED = re.compile(
    r"\b(?:expected|rumou?red|coming soon|upcoming|tba|tbd|to be announced|cancell?ed|not released|pre-?orders?)\b"
    r"|\bexp\.",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedDate:
    iso: str  # "2020-10-23", "2020-10", "2020-Q4" or "2020"
    precision: str  # day | month | quarter | year
    earliest: date


def _day(y: int, m: int, d: int) -> ParsedDate | None:
    try:
        dt = date(y, m, d)
    except ValueError:
        return None
    return ParsedDate(dt.isoformat(), "day", dt)


def _month(y: int, m: int) -> ParsedDate | None:
    if not 1 <= m <= 12:
        return None
    return ParsedDate(f"{y:04d}-{m:02d}", "month", date(y, m, 1))


def parse_date(text: str | None) -> ParsedDate | None:
    if not text:
        return None
    s = text.strip().lower().replace(",", " ")
    s = re.sub(r"\s+", " ", s)

    m = re.search(rf"{_Y}[-/.](\d{{1,2}})[-/.](\d{{1,2}})", s)  # 2020-10-23
    if m:
        return _day(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(rf"(\d{{1,2}})[/.](\d{{1,2}})[/.]{_Y}", s)  # 23.10.2020 / 10/23/2020
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        if a > 12:
            return _day(y, b, a)
        if b > 12:
            return _day(y, a, b)
        return ParsedDate(str(y), "year", date(y, 1, 1))  # ambiguous day/month order
    m = re.search(rf"{_M} {_D} {_Y}", s)  # October 23 2020
    if m:
        return _day(int(m[3]), MONTHS[m[1][:3]], int(m[2]))
    m = re.search(rf"{_D} {_M} {_Y}", s)  # 23 October 2020
    if m:
        return _day(int(m[3]), MONTHS[m[2][:3]], int(m[1]))
    m = re.search(rf"{_Y} {_M} {_D}\b", s)  # 2020 October 23 (GSMArena style)
    if m:
        return _day(int(m[1]), MONTHS[m[2][:3]], int(m[3]))
    m = re.search(rf"{_Y}[-/](\d{{1,2}})\b", s)  # 2020-10
    if m:
        return _month(int(m[1]), int(m[2]))
    m = re.search(rf"{_M} {_Y}", s) or re.search(rf"{_Y} {_M}", s)
    if m:
        a, b = m[1], m[2]
        y, mon = (int(b), a) if a[0].isalpha() else (int(a), b)
        return _month(y, MONTHS[mon[:3]])
    m = re.search(rf"\bq([1-4]) {_Y}", s) or re.search(rf"{_Y} q([1-4])\b", s)
    if m:
        q, y = (int(m[1]), int(m[2])) if len(m[1]) == 1 else (int(m[2]), int(m[1]))
        return ParsedDate(f"{y}-Q{q}", "quarter", date(y, 3 * q - 2, 1))
    m = re.search(rf"\b{_Y}\b", s)
    if m:
        y = int(m[1])
        return ParsedDate(str(y), "year", date(y, 1, 1))
    return None
