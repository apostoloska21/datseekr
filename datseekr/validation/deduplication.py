"""Merge records about the same entity found on several pages, and keep every source."""

from __future__ import annotations

import re
from collections import Counter

from ..schemas.models import ResearchPlan
from .regions import canonical_country, place_field
from .validator import entity_noun, norm


def _compact(text: str) -> str:
    """'Bartender 4', 'Bartender4' and 'bartender-4' -> 'bartender4'. '+' stays as 'plus':
    'Galaxy S23+' -> 'galaxys23plus', never the same as 'Galaxy S23'."""
    return re.sub(r"[\W_]+", "", text.lower().replace("+", "plus"))


_ICON_LETTER = re.compile(r"^([^\W\d_])\s+(?=(\w{2,}))")


def strip_icon_letter(name: str) -> str:
    """'S Sparrow Quantum' -> 'Sparrow Quantum': list pages put the first letter as an avatar/icon
    in front of the name. Only removed when the next word starts with that same letter."""
    m = _ICON_LETTER.match(name)
    if m and m.group(2)[0].lower() == m.group(1).lower():
        return name[m.end():]
    return name


def _clean_names(records: list[dict], key_fields: list[str], place: str | None) -> list[dict]:
    out = []
    for r in records:
        r = dict(r)
        k = key_fields[0]  # the name column ("company", "brand", "name")
        if isinstance(r.get(k), str):
            r[k] = strip_icon_letter(r[k].strip())
        if place and isinstance(r.get(place), str):
            r[place] = canonical_country(r[place]) or r[place]  # 'UK' -> 'United Kingdom'
        out.append(r)
    return out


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
    """'Poco'/'POCO' and 'Bartender 4'/'Bartender4' become one spelling (the most common one,
    ties: first seen). Only case, spaces and punctuation may differ."""
    out = [dict(r) for r in records]
    for field in fields:
        forms: dict[str, Counter] = {}
        for r in out:
            v = r.get(field)
            if isinstance(v, str) and v.strip():
                forms.setdefault(_compact(v), Counter())[v] += 1
        best = {k: max(c, key=lambda v: (c[v], -list(c).index(v))) for k, c in forms.items() if len(c) > 1}
        if best:
            for r in out:
                v = r.get(field)
                if isinstance(v, str) and _compact(v) in best:
                    r[field] = best[_compact(v)]
    return out


_ORG_SUFFIXES = {"inc", "corp", "corporation", "co", "company", "ltd", "limited", "llc", "plc", "gmbh", "ag",
                 "sa", "group", "holdings", "electronics", "technologies", "technology", "mobility", "mobile",
                 "international", "global"}


def _unify_org_names(records: list[dict], field: str) -> list[dict]:
    """'Motorola Mobility' and 'Motorola' become one name when the extra words are only company
    suffixes (Inc, Ltd, Mobility, Electronics...). The most common spelling wins."""
    counts: Counter = Counter(r[field] for r in records if isinstance(r.get(field), str) and r[field].strip())
    base_of: dict[str, str] = {}
    for v in counts:
        toks = norm(v).split()
        while len(toks) > 1 and toks[-1] in _ORG_SUFFIXES:
            toks = toks[:-1]
        base_of[v] = " ".join(toks)
    groups: dict[str, list[str]] = {}
    for v, b in base_of.items():
        groups.setdefault(b, []).append(v)
    best = {v: max(vs, key=lambda x: (counts[x], -len(x))) for vs in groups.values() if len(vs) > 1 for v in vs}
    if not best:
        return records
    return [{**r, field: best.get(r.get(field), r.get(field))} for r in records]


_BASE_WORDS = {"base", "standard", "regular", "vanilla"}
_SERIES = re.compile(r"^(?P<base>.+?)\s+series\s*\((?P<variants>[^)]+)\)\s*$", re.IGNORECASE)
_SLASH = re.compile(r"^(?P<base>[^/]+?)(?P<rest>(?:\s*/\s*[^/\s][^/]{0,15}){1,5})$")


def _join_variant(base: str, variant: str) -> str:
    """'Redmi K70' + 'K70E' -> 'Redmi K70E' (the variant is a full model code: replace the last word);
    'Redmi K60' + 'Pro' -> 'Redmi K60 Pro'."""
    head, _, last = base.rpartition(" ")
    first = variant.split()[0]
    lead = re.match(r"[A-Za-z]+", last)
    if head and lead and re.search(r"\d", first) and first.lower().startswith(lead.group(0).lower()):
        return f"{head} {variant}"
    return f"{base} {variant}"


def split_variants(name: str) -> list[str]:
    """One row per item: 'K60/Pro' -> ['K60', 'K60 Pro']; 'Pixel 11 Series (Base, Pro, Pro XL)' ->
    ['Pixel 11', 'Pixel 11 Pro', 'Pixel 11 Pro XL']. Every word comes from the original name."""
    m = _SERIES.match(name)
    if m:
        base = m["base"].strip()
        out = []
        for v in (x.strip() for x in m["variants"].split(",")):
            if v:
                out.append(base if v.lower() in _BASE_WORDS else f"{base} {v}")
        return list(dict.fromkeys(out)) or [name]
    m = _SLASH.match(name)
    # Only versioned names ("K60/Pro"): leaves "AC/DC", "TCP/IP" and "5/6" alone.
    if m and re.search(r"\d", m["base"]) and " " in m["base"].strip() and not re.search(r"\b\d+/\d+\b", name):
        base = m["base"].strip()
        if "(" in base:  # "Note 13 5G (China)/Pro 5G": too ambiguous to split safely
            return [name]
        variants = [v.strip() for v in m["rest"].split("/") if v.strip()]
        return list(dict.fromkeys([base, *(_join_variant(base, v) for v in variants)]))
    return [name]


def _split_rows(records: list[dict], field: str) -> list[dict]:
    out = []
    for r in records:
        v = r.get(field)
        names = split_variants(v) if isinstance(v, str) else [v]
        out.extend({**r, field: n} for n in names)
    return out


def _relabel_product_lines(records: list[dict], group: str, item: str) -> list[dict]:
    """brand='iPhone', model='12' -> brand='Apple', model='iPhone 12', but ONLY when another scraped row
    already has brand 'Apple' and model 'iPhone 12'. Nothing is guessed: the company name comes from
    data found on another page in the same run."""
    known: dict[str, tuple[str, str]] = {}
    for r in records:
        g, i = r.get(group), r.get(item)
        if g and i:
            known.setdefault(norm(i), (g, i))
    out = []
    for r in records:
        g, i = r.get(group), r.get(item)
        if g and i:
            g_toks = norm(g).split()
            candidates = [f"{g} {i}"] + ([f"{' '.join(g.split()[:-1])} {i}"] if len(g_toks) > 1 else [])
            for c in candidates:
                hit = known.get(norm(c))
                if hit and norm(hit[0]) != norm(g):
                    r = {**r, group: hit[0], item: hit[1]}
                    break
        out.append(r)
    return out


def _date_precision(value: str) -> int:
    if len(value) == 10:
        return 3
    if len(value) == 7 and "Q" not in value:
        return 2
    return 1 if "Q" in value else 0


_TRAILING_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_TYPE_WORDS = {"mod", "mods", "addon", "addons", "add", "on", "plugin", "plugins", "extension", "app"}


def _alias_base(name: str, noun: str) -> str:
    """'MC Command Center (MCCC)' -> 'mccommandcenter'; 'Slice of Life Mod' -> 'sliceoflife'."""
    words = _TRAILING_PAREN.sub("", name).split()
    while len(words) > 1 and (words[-1].lower() in _TYPE_WORDS or words[-1].lower() == noun):
        words.pop()
    return _compact(" ".join(words))


def _unify_item_aliases(records: list[dict], field: str, entity: str) -> list[dict]:
    """One item, one name: 'T.O.O.L.' / 'T.O.O.L. (Takes Objects Off Lot)' and 'Slice of Life' /
    'Slice of Life Mod' become the longer spelling. Only for a single identifying field: with
    brand + model, 'Note 13 5G (China)' is a different phone than 'Note 13 5G'."""
    noun = entity_noun(entity)
    names = {r[field] for r in records if isinstance(r.get(field), str) and r[field].strip()}
    groups: dict[str, list[str]] = {}
    for n in names:
        b = _alias_base(n, noun)
        if b:
            groups.setdefault(b, []).append(n)
    best = {n: max(ns, key=lambda x: (len(x), x)) for ns in groups.values() if len(ns) > 1 for n in ns}
    if not best:
        return records
    return [{**r, field: best.get(r.get(field), r.get(field))} for r in records]


def merge_records(records: list[dict], plan: ResearchPlan) -> list[dict]:
    key_fields = plan.key_fields or plan.field_names[:1]
    date_fields = {f.name for f in plan.fields if f.type == "date"}
    records = _clean_names(records, key_fields, place_field(plan.field_names))
    records = _unify_spelling(records, [f for f in plan.field_names if f not in date_fields])
    records = _split_rows(records, key_fields[-1])
    if len(key_fields) == 1:
        records = _unify_item_aliases(records, key_fields[0], plan.entity)
    if len(key_fields) > 1:  # the first key is the group (brand, company, venue...), never the item itself
        records = _unify_org_names(records, key_fields[0])
        records = _relabel_product_lines(records, key_fields[0], key_fields[1])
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
