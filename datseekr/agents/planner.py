"""Query Analyzer / Planner: turns a natural-language request into a ResearchPlan."""

from __future__ import annotations

import logging
import re
from datetime import date

from ..llm.base import BaseLLM, LLMError
from ..schemas.models import FieldFilter, FieldSpec, ResearchPlan
from ..validation.regions import canonical_country, countries_in_query, expand_region, place_field, regions_in_query

log = logging.getLogger("datseekr")

PLAN_SYSTEM = (
    "You are the planning module of a web research tool. You do NOT answer the question yourself. "
    "You decide what table to build and which web searches will find pages that contain the data."
)

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string"},
        "entity": {"type": "string"},
        "fields": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "type": {"type": "string", "enum": ["string", "date", "number", "url"]},
                },
                "required": ["name", "description", "type"],
            },
        },
        "key_fields": {"type": "array", "items": {"type": "string"}},
        "date_field": {"type": ["string", "null"]},
        "start_year": {"type": ["integer", "null"]},
        "end_year": {"type": ["integer", "null"]},
        "exclude_future": {"type": "boolean"},
        "coverage_field": {"type": ["string", "null"]},
        "coverage_targets": {"type": "array", "items": {"type": "string"}},
        "preferred_domains": {"type": "array", "items": {"type": "string"}},
        "search_queries": {"type": "array", "items": {"type": "string"}},
        "filters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"field": {"type": "string"}, "values": {"type": "array", "items": {"type": "string"}}},
                "required": ["field", "values"],
            },
        },
    },
    "required": ["intent", "entity", "fields", "key_fields", "search_queries"],
}


def _snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_")


def _years(query: str) -> tuple[int, int] | None:
    ys = sorted({int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", query)})
    if not ys:
        return None
    return (ys[0], ys[-1])


def plan_prompt(query: str, fields: list[str] | None, max_queries: int, today: date) -> str:
    field_hint = (f"The user requires exactly these fields: {', '.join(fields)}.\n" if fields else "")
    return f"""Today is {today.isoformat()}.
User research request:
\"\"\"{query.strip()}\"\"\"
{field_hint}
Produce a research plan as JSON:
- intent: one sentence describing the goal.
- entity: what ONE row of the output table is (e.g. "smartphone model").
- fields: 3-6 columns, snake_case names, with a description and type (string/date/number/url).
  Choose only facts that web pages state plainly and the same way on every page: names, a short
  description, dates/years, country, category, link. Prefer "description" over opinion or score
  columns (rating, score, reviews, popularity, pros/cons) unless the user asks for them.
  Do not add counts (downloads, views, likes, followers) or link columns unless the user asks.
- key_fields: the fields that identify a row: usually only the name field; add a second one only when
  the name alone is not unique (e.g. ["brand", "model"]). Never a category, type or description.
- date_field: the date field the time range applies to, or null.
- start_year / end_year: the requested time range, or null.
- exclude_future: true if the user wants only things that already happened (e.g. "released", "launched").
- coverage_field: the field that shows how broad the research is (e.g. "brand"), or null.
- coverage_targets: up to 15 values of coverage_field that a complete answer should include (used only to search).
- preferred_domains: up to 5 websites likely to publish this data in tables or lists.
- filters: conditions in the request that every row must meet, as {{"field": <one of your fields>,
  "values": [allowed values]}}. Example: "European companies" -> {{"field": "country", "values": ["Europe"]}}
  (a region name stands for all its countries). Only conditions the user actually stated; else [].
The request may be written in any language (e.g. Macedonian). Always use English snake_case field names.
- search_queries: {max_queries} diverse web search queries, mostly in English; if the request is not in
  English or concerns a non-English region, also add 1-2 queries in that language. Queries must be
  likely to find pages listing this data (list/table pages, per-year pages, per-coverage-value pages,
  databases). Do not answer the question.
"""


class Planner:
    def __init__(self, llm: BaseLLM, *, max_queries: int = 6, today: date | None = None):
        self.llm = llm
        self.max_queries = max_queries
        self.today = today or date.today()

    async def aplan(self, query: str, fields: list[str] | None = None) -> ResearchPlan:
        try:
            data = await self.llm.ajson(plan_prompt(query, fields, self.max_queries, self.today),
                                        system=PLAN_SYSTEM, json_schema=PLAN_SCHEMA)
            if not isinstance(data, dict):
                raise LLMError("plan is not an object")
            plan = self._build(query, fields, data)
        except (LLMError, ValueError, TypeError, KeyError) as exc:
            log.warning("planner failed (%s); using heuristic plan", exc)
            plan = self.fallback(query, fields)
        return plan

    def _build(self, query: str, fields: list[str] | None, data: dict) -> ResearchPlan:
        specs: list[FieldSpec] = []
        for f in data.get("fields") or []:
            if isinstance(f, dict) and f.get("name"):
                ftype = f.get("type") if f.get("type") in {"string", "date", "number", "url"} else "string"
                specs.append(FieldSpec(name=_snake(f["name"]), description=f.get("description", ""), type=ftype))
        if fields:  # user-specified fields always win, LLM only adds descriptions/types
            by_name = {s.name: s for s in specs}
            specs = [by_name.get(_snake(n)) or FieldSpec(name=_snake(n), type=_guess_type(n)) for n in fields]
        if not specs:
            raise ValueError("plan has no fields")
        names = [s.name for s in specs]
        for s in specs:
            if "date" in s.name:
                s.type = "date"

        key_fields = [k for k in (_snake(k) for k in data.get("key_fields") or []) if k in names] or names[:1]
        # Who made it is not part of what it is: name+author dropped 46 Sims 4 mods with no author on
        # the page and listed "Better Exceptions" twice when the author was misread.
        key_fields = [k for k in key_fields if not _PERSON.search(k)] or key_fields[:1]
        date_field = _snake(data["date_field"]) if data.get("date_field") else None
        date_fields = [s.name for s in specs if s.type == "date"]
        if date_field not in names:
            date_field = next((n for n in date_fields if "release" in n), date_fields[0] if date_fields else None)

        # Only years the request writes: "best Sims 4 mods" got an invented 2020-2026 range.
        rng = _years(query)
        coverage_field = _snake(data["coverage_field"]) if data.get("coverage_field") else None
        if coverage_field not in names:
            coverage_field = None

        queries = [q.strip() for q in data.get("search_queries") or [] if isinstance(q, str) and q.strip()]
        if not queries:
            queries = [query.strip()]
        return ResearchPlan(
            intent=data.get("intent") or query.strip(),
            entity=data.get("entity") or "item",
            fields=specs,
            key_fields=key_fields,
            date_field=date_field,
            date_range=rng,
            exclude_future=bool(data.get("exclude_future", _wants_past(query))),
            coverage_field=coverage_field,
            coverage_targets=[str(t) for t in data.get("coverage_targets") or []][:15],
            preferred_domains=[str(d) for d in data.get("preferred_domains") or []][:5],
            search_queries=list(dict.fromkeys(queries))[: self.max_queries],
            filters=_filters(data.get("filters"), names),
        )

    def fallback(self, query: str, fields: list[str] | None = None) -> ResearchPlan:
        names = [_snake(f) for f in (fields or ["name", "description", "date"])]
        specs = [FieldSpec(name=n, type=_guess_type(n)) for n in names]
        date_fields = [s.name for s in specs if s.type == "date"]
        one_line = " ".join(query.split())
        core = core_topic(query)
        rng = _years(query)
        queries = [f"{core} {rng[0]}-{rng[1]} list" if rng else f"{core} list"]
        if rng:
            queries += [f"{core} {y} list" for y in range(rng[0], rng[1] + 1)][: self.max_queries - 1]
        return ResearchPlan(
            intent=one_line, entity=core, fields=specs, key_fields=names[:1],
            date_field=next((n for n in date_fields if "release" in n), date_fields[0] if date_fields else None),
            date_range=rng, exclude_future=_wants_past(query), search_queries=queries,
        )


_PERSON = re.compile(r"(author|creator|developer|publisher|maker|artist|owner|uploader|maintainer)")


def _filters(raw, names: list[str]) -> list[FieldFilter]:
    out = []
    for f in raw or []:
        if isinstance(f, dict) and _snake(str(f.get("field", ""))) in names:
            values = [str(v).strip() for v in f.get("values") or [] if str(v).strip()]
            if values:
                out.append(FieldFilter(field=_snake(f["field"]), values=values))
    return out


def _stated_in(flt: FieldFilter, query: str, regions: list[str], countries: list[str] = ()) -> bool:
    """An LLM filter is kept only when the request itself states it: a region the request names
    ("European" -> Europe) or a proper name written in the request ("Germany", "NeurIPS").
    A small model sometimes invents conditions (category in [ui, combat]) or turns the topic itself
    into one (description in ["developing quantum computers"], 2026-12-05: 1 row left of 174);
    those are ignored. Lowercase phrases are the topic, not a condition, and so is a name that is
    not introduced by in/from/at/by... ("Christmas movies", "Sims 4 mods")."""
    q = " " + " ".join(re.sub(r"[^\w]+", " ", query).split()) + " "
    for v in flt.values:
        if canonical_country(v) and canonical_country(v) in countries:  # "South African" -> South Africa
            return True
        region = expand_region(v)
        if region is not None and any(expand_region(r) == region for r in regions):
            return True
        k = " ".join(re.sub(r"[^\w]+", " ", v).split())
        # The name must follow "in/from/at/by/..." ("companies in Germany", "papers at NeurIPS"); a
        # name that is part of the topic ("Christmas movies") is not a condition: genre=Christmas
        # dropped all 79 films on 2026-12-05 because no page writes a genre.
        if k and k[0].isupper() and len(k.split()) <= 3 and _introduced(k, q):
            return True
    return False


_PREP = r"(?:in|from|at|by|on|during|for|within|inside|во|од|на|за)"


def _introduced(name: str, query: str) -> bool:
    """'companies in Germany' -> True for 'Germany'; 'Christmas movies' -> False for 'Christmas'."""
    return re.search(rf"\b{_PREP}\s+(?:the\s+)?{re.escape(name)}\b", query, re.I) is not None


def resolve_filters(plan: ResearchPlan, query: str, *, add_place_field: bool = False) -> ResearchPlan:
    """Keep only filters on existing columns, and add the place the request states plainly
    ("European ...", "in South Africa", "South African ...", "европски ...") even when the LLM forgot
    it. A country wins over a region: "South African" is South Africa, not all of Africa.
    add_place_field=True adds a "country" column when the plan has none (only when the user did not
    choose the columns), so that the condition can be checked on what each page states."""
    regions = regions_in_query(query)
    countries = countries_in_query(query)
    place_values = countries or regions
    if add_place_field and place_values and place_field(plan.field_names) is None:
        spec = FieldSpec(name="country", type="string",
                         description="the country these facts are about, exactly as the page states it")
        plan = plan.model_copy(update={"fields": [*plan.fields, spec]})
    names = plan.field_names
    filters = [f for f in plan.filters if f.field in names and _stated_in(f, query, regions, countries)]
    place = place_field(names)
    # A broader place the LLM chose ("Africa" for "South African") was not stated, so it is gone by now.
    if place and place_values and not any(f.field == place for f in filters):
        filters.append(FieldFilter(field=place, values=place_values))
    return plan.model_copy(update={"filters": filters})


_LEAD = re.compile(r"^(please\s+)?(find|search( for)?|list(?!\s+of\b)|get|give me|show( me)?|collect|research)\s+", re.I)
_YEARS_SPAN = re.compile(r"\b(between|from|in|during|since)?\s*(19|20)\d{2}(\s*(and|to|-|–)\s*(19|20)\d{2})?\b", re.I)


def core_topic(query: str, max_words: int = 8) -> str:
    """'Find smartphones commercially released between 2020 and 2026. Extract ...' -> 'smartphones commercially released'"""
    first = re.split(r"(?<=[.!?])\s+|\n\s*\n", " ".join(query.split()) if "\n\n" not in query else query.strip())[0]
    first = " ".join(first.split()).rstrip(".!?")
    first = _LEAD.sub("", first)
    first = _YEARS_SPAN.sub(" ", first)
    words = first.split()
    return " ".join(words[:max_words]) or "items"


def _guess_type(name: str) -> str:
    n = name.lower()
    if "date" in n or n in {"released", "announced", "year"}:
        return "date"
    if "url" in n or "link" in n:
        return "url"
    return "string"


def _wants_past(query: str) -> bool:
    return bool(re.search(r"\b(released|launched|commercially|historical|already)\b", query, re.IGNORECASE))
