"""Two execution strategies over the same engine: AI Research (fixed) and Autonomous (agent loop)."""

from __future__ import annotations

import logging
import math

from ..schemas.models import Evaluation, IterationLog, ResearchPlan
from .evaluator import Evaluator
from .researcher import ResearchEngine

log = logging.getLogger("datseekr")


class AIResearchStrategy:
    """Understand -> generate queries -> find & scrape -> extract & structure. One controlled pass."""

    mode = "ai"

    async def arun(self, engine: ResearchEngine, plan: ResearchPlan, *, max_sources: int) -> list[IterationLog]:
        sources = await engine.discover(plan.search_queries, plan, limit=max_sources, iteration=1)
        raw = await engine.scrape_and_extract(sources, plan)
        rows = engine.consolidate(plan)
        return [IterationLog(iteration=1, queries=list(plan.search_queries), new_sources=len(sources),
                             pages_ok=sum(s.status == "ok" for s in sources), new_raw_records=raw,
                             total_rows=len(rows))]


class AutonomousResearchStrategy:
    """Plan -> discover -> scrape -> evaluate gaps -> re-search, until criteria are met or budget ends."""

    mode = "autonomous"

    def __init__(self, evaluator: Evaluator, *, max_iterations: int = 4):
        self.evaluator = evaluator
        self.max_iterations = max_iterations

    async def arun(self, engine: ResearchEngine, plan: ResearchPlan, *, max_sources: int) -> list[IterationLog]:
        logs: list[IterationLog] = []
        budget = max_sources
        # Spend ~40% of the budget on the broad first pass, then spread the rest over follow-ups.
        first = max(1, math.ceil(max_sources * 0.4)) if self.max_iterations > 1 else max_sources
        later = max(1, math.ceil((max_sources - first) / max(1, self.max_iterations - 1)))
        queries = list(plan.search_queries)
        prev_rows = 0
        for i in range(1, self.max_iterations + 1):
            limit = min(budget, first if i == 1 else later)
            if limit <= 0 or not queries:
                break
            sources = await engine.discover(queries, plan, limit=limit, iteration=i)
            budget -= len(sources)
            raw = await engine.scrape_and_extract(sources, plan) if sources else 0
            rows = engine.consolidate(plan)
            entry = IterationLog(iteration=i, queries=queries, new_sources=len(sources),
                                 pages_ok=sum(s.status == "ok" for s in sources), new_raw_records=raw,
                                 total_rows=len(rows))
            logs.append(entry)
            log.info("iteration %d: %d new sources, %d rows total", i, len(sources), len(rows))
            if i == self.max_iterations or budget <= 0:
                break
            if engine.deadline_passed():
                entry.evaluation = Evaluation(sufficient=False, reasoning="time limit reached; stopping")
                break
            if not sources and i > 1:
                entry.evaluation = Evaluation(sufficient=False, reasoning="no new sources found; stopping")
                break
            evaluation = await self.evaluator.aevaluate(plan, rows, engine.queries_done)
            entry.evaluation = evaluation
            if evaluation.sufficient:
                break
            if i > 1 and len(rows) == prev_rows and not evaluation.new_queries:
                break
            prev_rows = len(rows)
            queries = evaluation.new_queries
        return logs
