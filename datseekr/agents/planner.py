"""Query Analyzer / Planner: turns a natural-language request into a ResearchPlan."""

from __future__ import annotations

import logging
import re
from datetime import date

from ..llm.base import BaseLLM, LLMError
from ..schemas.models import FieldSpec, ResearchPlan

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
- fields: the columns, snake_case names, with a description and type (string/date/number/url).
- key_fields: the fields that identify a row uniquely (e.g. ["brand", "model"]).
- date_field: the date field the time range applies to, or null.
- start_year / end_year: the requested time range, or null.
- exclude_future: true if the user wants only things that already happened (e.g. "released", "launched").
- coverage_field: the field that shows how broad the research is (e.g. "brand"), or null.
- coverage_targets: up to 15 values of coverage_field that a complete answer should include (used only to search).
- preferred_domains: up to 5 websites likely to publish this data in tables or lists.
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
        date_field = _snake(data["date_field"]) if data.get("date_field") else None
        date_fields = [s.name for s in specs if s.type == "date"]
        if date_field not in names:
            date_field = next((n for n in date_fields if "release" in n), date_fields[0] if date_fields else None)

        rng = _years(query)
        if rng is None and data.get("start_year") and data.get("end_year"):
            rng = (int(data["start_year"]), int(data["end_year"]))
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
