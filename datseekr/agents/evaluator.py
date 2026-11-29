"""Gap evaluator for autonomous mode: is the data broad enough, and what should we search next?"""

from __future__ import annotations

import json
import logging
from collections import Counter

from ..llm.base import BaseLLM, LLMError
from ..schemas.models import Evaluation, ResearchPlan

log = logging.getLogger("datseekr")

EVAL_SYSTEM = (
    "You are the evaluation module of a web research agent. You judge whether the collected table is "
    "complete enough and propose new web searches to fill gaps. You never add data yourself."
)

EVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "reasoning": {"type": "string"},
        "missing": {"type": "array", "items": {"type": "string"}},
        "new_queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sufficient", "reasoning", "missing", "new_queries"],
}


def coverage_stats(plan: ResearchPlan, rows: list[dict]) -> dict:
    stats: dict = {"rows": len(rows)}
    if plan.coverage_field:
        c = Counter(str(r.get(plan.coverage_field) or "?") for r in rows)
        stats[f"rows_per_{plan.coverage_field}"] = dict(c.most_common(30))
    if plan.date_field:
        c = Counter((r.get(plan.date_field) or "unknown")[:4] for r in rows)
        stats[f"rows_per_year_of_{plan.date_field}"] = dict(sorted(c.items()))
    if rows:
        stats["empty_rate"] = {f: round(sum(1 for r in rows if not r.get(f)) / len(rows), 2)
                               for f in plan.field_names}
    return stats


def heuristic_gaps(plan: ResearchPlan, rows: list[dict]) -> tuple[list[str], list[str]]:
    """Gaps we can detect without an LLM: empty years and coverage targets with no rows."""
    missing: list[str] = []
    queries: list[str] = []
    if plan.date_field and plan.date_range:
        seen_years = {(r.get(plan.date_field) or "")[:4] for r in rows}
        for y in range(plan.date_range[0], plan.date_range[1] + 1):
            if str(y) not in seen_years:
                missing.append(f"no rows for {y}")
                queries.append(f"{plan.entity} {plan.date_field.replace('_', ' ')} {y} list")
    if plan.coverage_field and plan.coverage_targets:
        seen = {str(r.get(plan.coverage_field) or "").lower() for r in rows}
        for t in plan.coverage_targets:
            if not any(t.lower() in s or s in t.lower() for s in seen if s):
                missing.append(f"no rows for {plan.coverage_field}={t}")
                yrs = f" {plan.date_range[0]}-{plan.date_range[1]}" if plan.date_range else ""
                queries.append(f"{t} {plan.entity} {plan.date_field.replace('_', ' ') if plan.date_field else ''}"
                               f"{yrs}".replace("  ", " "))
    return missing, queries


class Evaluator:
    def __init__(self, llm: BaseLLM, *, max_new_queries: int = 5, target_rows: int | None = None):
        self.llm = llm
        self.max_new_queries = max_new_queries
        self.target_rows = target_rows

    async def aevaluate(self, plan: ResearchPlan, rows: list[dict], queries_done: list[str]) -> Evaluation:
        stats = coverage_stats(plan, rows)
        h_missing, h_queries = heuristic_gaps(plan, rows)
        prompt = f"""Research goal: {plan.intent}
One row = one {plan.entity}. Fields: {", ".join(plan.field_names)}.
Time range: {plan.date_range or "any"}. Should cover {plan.coverage_field or "-"}: {", ".join(plan.coverage_targets) or "-"}.
{f"Target number of rows: {self.target_rows}." if self.target_rows else ""}

Current table statistics:
{json.dumps(stats, ensure_ascii=False, indent=1)}

Detected gaps: {"; ".join(h_missing) or "none"}

Searches already done:
{json.dumps(queries_done, ensure_ascii=False)}

Is the table broad and complete enough for the goal? If not, list what is missing and give up to
{self.max_new_queries} NEW web search queries (different from those already done) that would find
pages with the missing rows. Return JSON."""
        try:
            data = await self.llm.ajson(prompt, system=EVAL_SYSTEM, json_schema=EVAL_SCHEMA)
            ev = Evaluation(
                sufficient=bool(data.get("sufficient")),
                reasoning=str(data.get("reasoning", "")),
                missing=[str(m) for m in data.get("missing") or []],
                new_queries=[str(q) for q in data.get("new_queries") or [] if str(q).strip()],
            )
        except (LLMError, AttributeError, ValueError) as exc:
            log.warning("evaluator failed (%s); using heuristic gaps", exc)
            ev = Evaluation(sufficient=not h_missing and bool(rows), reasoning="heuristic evaluation")

        # Hard facts override the LLM: empty rows, unmet target, or detected gaps mean "not sufficient".
        if not rows or (self.target_rows and len(rows) < self.target_rows):
            ev.sufficient = False
        if h_missing and ev.sufficient:
            ev.sufficient = False
            ev.reasoning += f" (overridden: {len(h_missing)} coverage gaps detected)"
        ev.missing = list(dict.fromkeys(ev.missing + h_missing))
        done = {q.lower().strip() for q in queries_done}
        merged = [q for q in dict.fromkeys(ev.new_queries + h_queries) if q.lower().strip() not in done]
        ev.new_queries = merged[: self.max_new_queries]
        return ev
