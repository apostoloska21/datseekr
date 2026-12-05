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
from .regions import countries_in, expand_region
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


def apply_filters(rows: list[dict], plan: ResearchPlan, *, strict: bool = True) -> tuple[list[dict], dict]:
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
        if any(v is None for v in verdicts):
            if strict:
                report["dropped_filter_unknown"] += 1
                continue
            row = {**row, "verified": False}
            report["kept_filter_unknown"] += 1
        kept.append(row)
    return kept, dict(report)
