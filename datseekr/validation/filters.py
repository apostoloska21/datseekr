"""Apply conditions from the request ("European companies") to the merged rows.

A filter only removes rows. It is judged on the value the scraped page states:
- the value matches an allowed value (or a country of an allowed region)  -> kept
- the value names something else (e.g. country "Canada" for "European")   -> dropped
- the value is empty or unrecognised: strict=True drops it (not proven), strict=False keeps it
  with verified=False.
"""

from __future__ import annotations

from collections import Counter

from ..schemas.models import FieldFilter, ResearchPlan
import re

from .regions import countries_in, expand_region, regions_in_query
from .validator import norm


def _match(value: str | None, flt: FieldFilter) -> bool | None:
    """True = allowed, False = clearly not allowed, None = unknown."""
    if not value or not str(value).strip():
        return None
    allowed_countries: set[str] = set()
    plain: list[str] = []
    for v in flt.values:
        region = expand_region(v)
        if region:
            allowed_countries |= region
        else:
            plain.append(v)
    region_of_value = expand_region(value)  # the page says just "Europe"
    if region_of_value and allowed_countries:
        return region_of_value <= allowed_countries
    named = countries_in(value)
    allowed_countries |= {c for v in plain for c in countries_in(v)}
    if named:
        return bool(named & allowed_countries) if allowed_countries else None
    nv = norm(value)
    if any(norm(p).strip() and norm(p) in nv for p in plain):
        return True
    # Not a known country and not a listed value: we cannot tell.
    return None if allowed_countries else False


def _allowed_countries(flt: FieldFilter) -> set[str]:
    out: set[str] = set()
    for v in flt.values:
        out |= expand_region(v) or countries_in(v)
    return out


def page_context(title: str, url: str) -> str:
    """'List of 458 Telecom Companies in South Africa' + 'companydata.com/south-africa/telecom' as text."""
    path = re.sub(r"^https?://[^/]+", "", url or "")
    return f"{title or ''} {re.sub(r'[-_/.]+', ' ', path)}"


def page_says(context: str, flt: FieldFilter) -> bool:
    """The page itself is about the allowed place: its title or address names it, and names no other
    place. 'Best-selling EVs in Europe' proves 'in Europe' for every car on that page; this is still
    evidence from the page, never from the model's memory."""
    allowed = _allowed_countries(flt)
    if not allowed or not context.strip():
        return False
    regions = [expand_region(r) or set() for r in regions_in_query(context)]
    named = countries_in(context)
    if not regions and not named:
        return False
    return all(r <= allowed for r in regions) and named <= allowed


def apply_filters(rows: list[dict], plan: ResearchPlan, *, strict: bool = True,
                  contexts: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    report: Counter = Counter()
    if not plan.filters:
        return rows, {}
    names = set(plan.field_names)
    filters = [f for f in plan.filters if f.field in names and f.values]
    kept: list[dict] = []
    for row in rows:
        verdicts = [_match(row.get(f.field), f) for f in filters]
        if any(v is False for v in verdicts):
            report["dropped_filter_mismatch"] += 1
            continue
        if contexts and any(v is None for v in verdicts):
            ctx = [contexts.get(u, "") for u in row.get("sources") or [row.get("source_url", "")]]
            new = [True if v is None and any(page_says(c, f) for c in ctx) else v
                   for v, f in zip(verdicts, filters)]
            if new != verdicts:
                report["kept_filter_from_page_title"] += 1
            verdicts = new
        if any(v is None for v in verdicts):
            if strict:
                report["dropped_filter_unknown"] += 1
                continue
            row = {**row, "verified": False}
            report["kept_filter_unknown"] += 1
        kept.append(row)
    return kept, dict(report)
