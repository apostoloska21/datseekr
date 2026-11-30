"""Merge records about the same entity found on several pages, and keep every source."""

from __future__ import annotations

from collections import Counter

from ..schemas.models import ResearchPlan
from .validator import norm


def dedup_key(record: dict, key_fields: list[str]) -> tuple[str, ...] | None:
    parts: list[str] = []
    prefix_tokens: list[str] = []
    for field in key_fields:
        toks = norm(record.get(field)).split()
        # "Samsung" + "Samsung Galaxy S21" == "Samsung" + "Galaxy S21"
        while prefix_tokens and toks[: len(prefix_tokens)] == prefix_tokens:
            toks = toks[len(prefix_tokens):]
        if not toks and not parts:
            return None
        parts.append(" ".join(toks))
        prefix_tokens = norm(record.get(field)).split() or prefix_tokens
    return tuple(parts) if any(parts) else None


def _strip_key_prefixes(rec: dict, key_fields: list[str]) -> dict:
    """model="Samsung Galaxy S21" with brand="Samsung" becomes model="Galaxy S21"."""
    out = dict(rec)
    for prev, field in zip(key_fields, key_fields[1:]):
        p, v = out.get(prev), out.get(field)
        if p and v and v.lower().startswith(p.lower() + " "):
            out[field] = v[len(p) + 1:].strip()
    return out


def _unify_spelling(records: list[dict], fields: list[str]) -> list[dict]:
    """'Poco' and 'POCO' become one spelling (the most common one, ties: first seen)."""
    out = [dict(r) for r in records]
    for field in fields:
        forms: dict[str, Counter] = {}
        for r in out:
            v = r.get(field)
            if isinstance(v, str) and v.strip():
                forms.setdefault(norm(v), Counter())[v] += 1
        best = {k: max(c, key=lambda v: (c[v], -list(c).index(v))) for k, c in forms.items() if len(c) > 1}
        if best:
            for r in out:
                v = r.get(field)
                if isinstance(v, str) and norm(v) in best:
                    r[field] = best[norm(v)]
    return out


def _date_precision(value: str) -> int:
    if len(value) == 10:
        return 3
    if len(value) == 7 and "Q" not in value:
        return 2
    return 1 if "Q" in value else 0


def merge_records(records: list[dict], plan: ResearchPlan) -> list[dict]:
    key_fields = plan.key_fields or plan.field_names[:1]
    date_fields = {f.name for f in plan.fields if f.type == "date"}
    records = _unify_spelling(records, [f for f in plan.field_names if f not in date_fields])
    groups: dict[tuple, list[dict]] = {}
    for rec in records:
        rec = _strip_key_prefixes(rec, key_fields)
        key = dedup_key(rec, key_fields)
        if key is not None:
            groups.setdefault(key, []).append(rec)

    rows: list[dict] = []
    for group in groups.values():
        row: dict = {}
        conflicts: dict[str, list[str]] = {}
        for field in plan.field_names:
            values = [r[field] for r in group if r.get(field)]
            if not values:
                row[field] = None
                continue
            counts = Counter(values)
            if field in date_fields:
                # Most sources wins; ties go to the more precise date.
                best = max(counts, key=lambda v: (counts[v], _date_precision(v), -values.index(v)))
                distinct = {v for v in counts if not best.startswith(v)}
            else:
                best = max(counts, key=lambda v: (counts[v], -values.index(v)))
                distinct = {v for v in counts if norm(v) not in norm(best) and norm(best) not in norm(v)}
            row[field] = best
            if distinct:
                conflicts[field] = sorted({best, *distinct})
        sources = list(dict.fromkeys(r["source_url"] for r in group))
        row["source_url"] = sources[0]
        row["evidence"] = next((r["evidence"] for r in group if r.get("evidence")), "")
        row["n_sources"] = len(sources)
        row["verified"] = any(r.get("verified", True) for r in group)
        row["sources"] = sources
        row["conflicts"] = conflicts or None
        rows.append(row)

    if plan.date_field:
        rows.sort(key=lambda r: (r.get(plan.date_field) or "9999", *(str(r.get(k) or "") for k in key_fields)))
    return rows
