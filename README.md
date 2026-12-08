# datseekr

Open-source web research for Python. You ask a question in plain language (any language); datseekr **searches the web,
scrapes the pages, extracts a structured table and proves every row with a source and an evidence quote.**

The LLM is only used to plan searches, read pages and judge gaps. It never supplies facts: any value that
cannot be found on a scraped page is removed by the validator.

```python
from datseekr import WebScout

scout = WebScout(mode="autonomous", llm="ollama", model="qwen3:4b")

result = scout.scrape(
    query="Find smartphones commercially released between 2020 and 2026. "
          "Extract brand, model, announcement date, commercial release date and release country.",
    max_sources=30,
    output="csv",
)

result.data              # list of dicts, one per row (with source_url + evidence)
result.sources           # every URL considered, with status and how many rows it gave
result.research_report   # Markdown: plan, iterations, validation, sources
result.metadata          # timings, queries, counts
result.to_dataframe()    # pandas
result.save("phone_release_dates.csv")
```

## Two research modes, one engine

| | `mode="ai"` AI Research | `mode="autonomous"` Agent |
|---|---|---|
| Flow | understand → generate queries → find & scrape → extract | plan → discover & rank → scrape & extract → **evaluate gaps → new searches → repeat** |
| Speed | fast, predictable | slower, deeper |
| Stops | after one pass | when coverage is good, budget (`max_sources`) is spent, or `max_iterations` reached |

Scraping always happens in both modes. Both drive the same `ResearchEngine`
(search → rank → fetch → extract → validate → de-duplicate); only planning and stopping differ.
In autonomous mode, if only Samsung and Apple were found, the evaluator notices the missing brands and
years and searches for them. Hard checks (empty years, missing coverage targets, `target_rows`) override
an over-confident LLM.

```
User query ─► Planner (intent, fields, date range, queries)
                 │
        ┌────────┴─────────┐
   AI strategy       Autonomous strategy ◄─── Evaluator (gaps → new queries)
        └────────┬─────────┘
                 ▼
   Search (DuckDuckGo / SearxNG) ─► SourceRanker ─► Fetcher (httpx / Crawl4AI)
                 ▼
   Extractor (LLM reads ONLY page text) ─► Validator (grounding, dates) ─► Dedup/merge
                 ▼
            ResearchResult (data · sources · report · CSV/JSON/DataFrame)
```

## How "no answers from training data" is enforced

1. The extractor prompt only contains the scraped page text and asks for a verbatim `evidence` quote.
2. The validator drops a row if its evidence is not on the page, and blanks any single value
   (e.g. a country) that does not appear on the page.
3. Dates are normalised (`2020, October 23`, `23.10.2020`, `Oct 2020`, `Q3 2021` …). With
   "released"/"commercially" queries, rows marked *expected / coming soon / rumored* or dated in the future
   are dropped.
4. An optional topic check (`topic_check=True`) removes rows that are on the page but are not the kind of thing asked for
   (e.g. a video game on a "2026 tech launches" page when you asked for phones). It can only remove rows.
5. Rows found on several sites are merged; `n_sources`, `sources` and `conflicts` show agreement.

## Install

```bash
pip install datseekr
ollama pull qwen3:4b          # the local LLM; keep the Ollama app running
```

Works in a script, a terminal or a Jupyter notebook cell:

```python
import datseekr
res = datseekr.scrape("Find European companies developing quantum computers", mode="ai", time_limit=600)
res.to_dataframe()
```

Optional real browser for pages that block plain requests: `pip install "datseekr[browser]" && crawl4ai-setup`.

### From source (to develop datseekr)

```bash
git clone https://github.com/apostoloska21/datseekr.git && cd datseekr
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ollama pull qwen3:4b          # keep `ollama serve` running
pytest                        # offline tests, no network or Ollama needed
python examples/phone_release_dates.py
```

JavaScript-heavy sites (from source): `pip install -e ".[browser]" && crawl4ai-setup`. The default `fetcher="auto"` then
retries empty or 403 pages with a real browser automatically (robots.txt is never bypassed).

Command line:

```bash
datseekr "Find smartphones commercially released 2020-2026" --mode autonomous \
  --recipe products-release-dates -o phones.csv --report report.md --time-limit 900
```

## Output folder

Every run is saved automatically to `output/<date>_<topic>/` (`data.csv`, `data.json` with sources and
metadata, `report.md`). `result.save("phones.csv")` with a bare file name also writes into `output/`.
Use `WebScout(output_dir="somewhere")` or `autosave=False` to change this.

## Troubleshooting

See [CLAUDE.md](CLAUDE.md#troubleshooting-from-the-first-real-run-2026-11-29): Ollama not running or
model not downloaded (datseekr stops with a clear message), model too large for memory (use `qwen3:4b`),
HTTP 403 pages (install the `browser` extra).

## Options

```python
WebScout(
    mode="ai" | "autonomous",
    llm="ollama" | "openai" | BaseLLM(),   # "openai" = any OpenAI-compatible server (LM Studio, vLLM, llama.cpp)
    model="qwen3:4b",
    search="duckduckgo" | "searxng" | "brave" | "tavily" | SearchBackend(),  # brave/tavily: BRAVE_API_KEY / TAVILY_API_KEY
    fetcher="auto" | "httpx" | "crawl4ai" | BaseFetcher(),
    max_sources=20, max_iterations=4,
    preferred_domains=[...], blocked_domains=[...],
    strict=True,              # drop rows whose evidence is not on the page; False = keep with verified=False
    speed="fast" | "thorough",  # fast: up to 3 chunks/page, 30 min limit; thorough: up to 8, no limit
    topic_check=False,        # True: LLM drops rows that are on the page but not what you asked for (can only remove;
                              # small models like qwen3:4b also remove real items, so it is off by default)
    respect_robots=True,      # honour robots.txt
    llm_options={"host": "http://localhost:11434", "num_ctx": 8192},
    verbose=False,
)
scout.scrape(query, mode=None, max_sources=None, output="json"|"csv"|"dataframe"|"markdown",
             fields=None,             # ["brand", "model"], [FieldSpec(...)] or a pydantic model class
             recipe=None,             # "products-release-dates" | "papers" | "companies" | Recipe(...)
             max_iterations=None, target_rows=None, time_limit=None)
await scout.ascrape(...)      # async version
WebScout.scrape(query, mode="ai", model="qwen3:4b")   # one-off call without creating an instance
datseekr.scrape(query, mode="autonomous")              # same, shortest form (import datseekr)
```

`scrape()` works in scripts and inside Jupyter notebooks.

### Recipes

A recipe is an optional preset for one kind of research: columns, row identity, date rules and good
sources. Without a recipe the planner designs the table from your question, so any query works.

```python
from datseekr import Recipe, register_recipe, list_recipes
from datseekr.schemas.models import FieldSpec

list_recipes()   # {'companies': ..., 'papers': ..., 'products-release-dates': ...}
register_recipe(Recipe(name="startups", description="Startups with funding",
                       fields=[FieldSpec(name="company"), FieldSpec(name="amount_usd", type="number")],
                       key_fields=["company"]))
```

## Project layout

```
datseekr/
  client.py              WebScout (public API, sync + async)
  agents/                planner, researcher (shared engine), evaluator, orchestrator (2 strategies)
  discovery/             search backends, source ranking
  scraping/              fetchers (httpx, Crawl4AI), HTML→text, LLM extractor
  llm/                   BaseLLM, Ollama, OpenAI-compatible
  schemas/               pydantic models, ResearchResult
  validation/            grounding validator, date parsing, de-duplication
  exporters/             research report
  recipes.py             optional presets: products-release-dates, papers, companies
tests/                   offline end-to-end tests with fake search/LLM/pages
examples/
```

## Roadmap

- Chrome extension as a second interface over the same core (via a small local HTTP API)
- Pagination/link-following inside list sites, PDF sources
- Per-domain caching and resumable runs
- Benchmarks: smartphone release dates 2020–2026 (first), papers, company lists

Please scrape responsibly: robots.txt is respected by default, requests are rate-limited, and you are
responsible for complying with each site's terms.
