"""The public entry point: WebScout."""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from .agents.evaluator import Evaluator
from .agents.orchestrator import AIResearchStrategy, AutonomousResearchStrategy
from .agents.planner import Planner, resolve_filters
from .agents.researcher import ResearchEngine
from .discovery.search import SearchBackend, get_search
from .discovery.source_ranker import SourceRanker
from .exporters.report import build_report
from .llm import BaseLLM, get_llm
from .schemas.models import ResearchPlan, utcnow
from .schemas.result import OUTPUT_FORMATS, ResearchResult
from .recipes import Recipe, apply_overrides, fields_from_schema, get_recipe
from .schemas.models import FieldSpec
from .scraping.crawler import BaseFetcher, get_fetcher
from .scraping.extractor import Extractor
from .validation.relevance import RelevanceFilter, item_name

log = logging.getLogger("datseekr")
MODES = {"ai", "autonomous"}

# speed="fast": read at most 3 chunks per page and stop starting new work after 30 min.
# speed="thorough": read up to 8 chunks per page, no time limit (2026-12-03 run: 304 rows in 80 min).
SPEEDS: dict[str, dict] = {
    "fast": {"max_chunks_per_page": 3, "time_limit": 30 * 60},
    "thorough": {"max_chunks_per_page": 8, "time_limit": None},
}
FieldsArg = list[str] | list[FieldSpec] | type[BaseModel] | None


def _resolve_fields(fields: FieldsArg) -> list[FieldSpec] | None:
    if fields is None:
        return None
    if isinstance(fields, type) and issubclass(fields, BaseModel):
        return fields_from_schema(fields)
    specs = []
    for f in fields:
        if isinstance(f, FieldSpec):
            specs.append(f)
        else:
            name = re.sub(r"[^0-9a-z]+", "_", str(f).strip().lower()).strip("_")
            specs.append(FieldSpec(name=name, type="date" if "date" in name else "string"))
    return specs or None


def _run_sync(coro):
    """Run a coroutine from sync code, also inside Jupyter where a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class _hybridmethod:
    """Lets both `WebScout.scrape(...)` and `WebScout(...).scrape(...)` work."""

    def __init__(self, func):
        self.func = func
        functools.update_wrapper(self, func)

    def __get__(self, obj, cls):
        if obj is not None:
            return functools.partial(self.func, obj)
        ctor_params = set(inspect.signature(cls.__init__).parameters) - {"self"}
        call_params = set(inspect.signature(self.func).parameters)

        @functools.wraps(self.func)
        def on_class(*args, **kwargs):
            ctor = {k: kwargs.pop(k) for k in list(kwargs) if k in ctor_params and k not in call_params}
            if "mode" in kwargs:
                ctor["mode"] = kwargs["mode"]
            return self.func(cls(**ctor), *args, **kwargs)

        return on_class


class WebScout:
    """Real web research: search, scrape, extract, validate. Never answers from LLM memory.

    >>> scout = WebScout(mode="autonomous", llm="ollama", model="qwen3:4b")
    >>> result = scout.scrape("Find smartphones commercially released between 2020 and 2026 ...")
    >>> result.to_dataframe()
    """

    def __init__(
        self,
        mode: str = "ai",
        llm: str | BaseLLM = "ollama",
        model: str | None = None,
        *,
        search: str | SearchBackend = "duckduckgo",
        fetcher: str | BaseFetcher = "auto",
        max_sources: int = 20,
        max_iterations: int = 4,
        max_queries: int = 6,
        results_per_query: int = 10,
        strict: bool = True,
        speed: str = "fast",
        topic_check: bool = False,  # opt-in: with qwen3:4b it removed real phones (2026-12-03 run)
        respect_robots: bool = True,
        preferred_domains: list[str] | None = None,
        blocked_domains: list[str] | None = None,
        llm_options: dict | None = None,
        today: date | None = None,
        output_dir: str | Path | None = "output",
        autosave: bool = True,
        user_agent: str | None = None,
        verbose: bool = False,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
        self.mode = mode
        self.llm = get_llm(llm, model, **(llm_options or {}))
        self._search = search
        self._fetcher = fetcher
        self.respect_robots = respect_robots
        self.max_sources = max_sources
        self.max_iterations = max_iterations
        self.max_queries = max_queries
        self.results_per_query = results_per_query
        self.strict = strict
        self.topic_check = topic_check
        _check_speed(speed)
        self.speed = speed
        self.preferred_domains = preferred_domains
        self.blocked_domains = blocked_domains
        self.today = today
        self.output_dir = Path(output_dir) if output_dir else None
        self.autosave = autosave and self.output_dir is not None
        self.user_agent = user_agent
        if verbose:
            logging.basicConfig(format="%(asctime)s datseekr %(message)s", datefmt="%H:%M:%S")
            log.setLevel(logging.INFO)

    def __repr__(self) -> str:
        return f"WebScout(mode={self.mode!r}, llm={self.llm!r})"

    # ------------------------------------------------------------------ public API
    @_hybridmethod
    def scrape(self, query: str, *, mode: str | None = None, max_sources: int | None = None,
               output: str = "json", fields: FieldsArg = None, recipe: str | Recipe | None = None,
               max_iterations: int | None = None, target_rows: int | None = None,
               time_limit: float | None = None, plan: ResearchPlan | None = None,
               speed: str | None = None) -> ResearchResult:
        """Run research synchronously (works in scripts and in Jupyter). See `ascrape` for arguments."""
        return _run_sync(self.ascrape(query, mode=mode, max_sources=max_sources, output=output, fields=fields,
                                      recipe=recipe, max_iterations=max_iterations, target_rows=target_rows,
                                      time_limit=time_limit, plan=plan, speed=speed))

    @_hybridmethod
    async def ascrape(self, query: str, *, mode: str | None = None, max_sources: int | None = None,
                      output: str = "json", fields: FieldsArg = None, recipe: str | Recipe | None = None,
                      max_iterations: int | None = None, target_rows: int | None = None,
                      time_limit: float | None = None, plan: ResearchPlan | None = None,
                      speed: str | None = None) -> ResearchResult:
        """Run research asynchronously.

        Args:
            query: what to research, in natural language.
            mode: "ai" (controlled single pass) or "autonomous" (iterative agent loop).
            max_sources: maximum number of web pages to scrape.
            output: default format for `result.export()` / `result.save()`: json, csv, dataframe, markdown.
            fields: force the output columns: a list of names (["brand", "model", "release_date"]),
                a list of FieldSpec, or a pydantic model class. The user's columns always win.
            recipe: a preset for a kind of research ("products-release-dates", "papers", "companies"
                or your own Recipe). See `datseekr.recipes.list_recipes()`.
            max_iterations: autonomous mode only.
            target_rows: autonomous mode keeps searching until at least this many rows exist.
            time_limit: seconds; no new pages or iterations start after it (results so far are kept).
            plan: skip the planner and use this ResearchPlan.
            speed: "fast" (default: up to 3 chunks per page, 30 min limit) or "thorough" (up to 8 chunks
                per page, no limit: more rows, slower). An explicit time_limit always wins.
        """
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
        if output.lower() not in OUTPUT_FORMATS:
            raise ValueError(f"output must be one of {sorted(OUTPUT_FORMATS)}")
        max_sources = max_sources or self.max_sources
        speed = speed or self.speed
        _check_speed(speed)
        preset = SPEEDS[speed]
        if time_limit is None:
            time_limit = preset["time_limit"]
        started, t0 = utcnow(), time.time()  # wall clock: monotonic clocks pause while a Mac sleeps

        search = get_search(self._search)
        fetch_opts: dict = {}
        if self._fetcher in ("httpx", "auto"):
            fetch_opts["respect_robots"] = self.respect_robots
            if self.user_agent:
                fetch_opts["user_agent"] = self.user_agent
        try:
            await self.llm.acheck()  # fail fast: Ollama not running or model not downloaded
        except Exception:
            await self.llm.aclose()
            raise
        fetcher = get_fetcher(self._fetcher, **fetch_opts)
        recipe_obj = get_recipe(recipe) if recipe is not None else None
        field_specs = _resolve_fields(fields)
        engine = ResearchEngine(
            search=search, fetcher=fetcher, extractor=Extractor(self.llm, max_chunks_per_page=preset["max_chunks_per_page"]),
            ranker=SourceRanker(self.preferred_domains, self.blocked_domains),
            results_per_query=self.results_per_query, strict=self.strict, today=self.today,
            deadline=(time.time() + time_limit) if time_limit else None,
            relevance=RelevanceFilter(self.llm) if self.topic_check else None,
        )
        try:
            if plan is None:
                names = [f.name for f in (field_specs or (recipe_obj.fields if recipe_obj else []))] or None
                plan = await Planner(self.llm, max_queries=self.max_queries,
                                     today=self.today).aplan(query, names)
                plan = apply_overrides(plan, field_specs, recipe_obj)
                plan = resolve_filters(plan, query, add_place_field=not field_specs and recipe_obj is None)
            log.info("plan: %s", plan.model_dump_json())
            if mode == "ai":
                strategy = AIResearchStrategy()
            else:
                strategy = AutonomousResearchStrategy(
                    Evaluator(self.llm, target_rows=target_rows), max_iterations=max_iterations or self.max_iterations
                )
            iterations = await strategy.arun(engine, plan, max_sources=max_sources)
        finally:
            await engine.aclose()
            await self.llm.aclose()

        sources = sorted(engine.sources.values(), key=lambda s: (s.iteration, -s.score))
        metadata = {
            "mode": mode,
            "llm": f"{self.llm.name}:{self.llm.model}",
            "search": getattr(search, "name", type(search).__name__),
            "fetcher": getattr(fetcher, "name", type(fetcher).__name__),
            "started_at": started.isoformat(),
            "finished_at": utcnow().isoformat(),
            "duration_s": round(time.time() - t0, 1),
            "iterations": len(iterations),
            "recipe": recipe_obj.name if recipe_obj else None,
            "strict": self.strict,
            "topic_check": self.topic_check,
            "speed": speed,
            "time_limit_s": time_limit,
            "time_limit_hit": engine.deadline_passed(),
            "chunks_skipped_time_limit": engine.extractor.skipped_chunks,
            "queries": list(engine.queries_done),
            "sources_considered": len(sources),
            "pages_read": sum(s.status == "ok" for s in sources),
            "pages_failed": sum(s.status in {"failed", "blocked"} for s in sources),
            "rows": len(engine.rows),
            "validation": engine.validation_report,
            "off_topic": [{"item": item_name(r, plan), "source_url": r.get("source_url")} for r in engine.off_topic],
            "iteration_log": [it.model_dump(mode="json") for it in iterations],
        }
        report = build_report(query=query, mode=mode, plan=plan, iterations=iterations, sources=sources,
                              rows=engine.rows, validation=engine.validation_report, metadata=metadata)
        result = ResearchResult(query=query, data=engine.rows, sources=sources, research_report=report,
                                metadata=metadata, plan=plan, output=output.lower(), output_dir=self.output_dir)
        if self.autosave:
            run_dir = result.save_run()
            log.info("saved results to %s", run_dir)
        return result


def _check_speed(speed: str) -> None:
    if speed not in SPEEDS:
        raise ValueError(f"speed must be one of {sorted(SPEEDS)}, got {speed!r}")
