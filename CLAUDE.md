# CLAUDE.md — datseekr

Guide for Claude (and humans) working on this repository. Owner: Martina. Talk to her in Macedonian.

## What datseekr is

An open-source, general-purpose **web research** package. The user asks a question in plain language
(any language); datseekr searches the web, scrapes pages, extracts a structured table and backs every
row with a source URL and a verbatim evidence quote. Smartphone release dates 2020–2026 are only the
first benchmark, never the design target.

```python
from datseekr import WebScout
result = WebScout(mode="ai", model="qwen3:4b").scrape("Find European companies developing quantum computers")
result.to_dataframe(); result.research_report; result.sources
```

## Non-negotiable principles

1. **Never answer from LLM memory.** The LLM plans searches, reads page text and judges gaps. Every
   output value must appear on a scraped page. `Validator` drops rows whose evidence is not on the page
   and blanks values not on the page (`strict=False` keeps them flagged `verified=False`).
   Never weaken this to get more rows. The model's training cutoff does not matter.
2. **One shared engine, two strategies.** `ResearchEngine` = search → rank → fetch → extract → validate
   → dedup. `mode="ai"` runs one controlled pass; `mode="autonomous"` loops: evaluate gaps → new
   searches → repeat. Scraping always runs in both modes.
3. **Nothing domain-specific in the core.** Domain knowledge goes in optional recipes (`recipes.py`).
4. **Two interfaces, one core.** Python SDK now; the Chrome extension (later) talks to the same core
   through a small local API server (FastAPI). No business logic in the extension.

## Decisions agreed with Martina (2026-11-29)

| Topic | Decision |
|---|---|
| Name | `datseekr` for pip and import; class `WebScout` |
| LLM | Ollama first (default `qwen3:4b`), pluggable `BaseLLM`; OpenAI-compatible backend exists |
| Search | DuckDuckGo default (`ddgs`, region `us-en`), plus SearxNG, Brave (`BRAVE_API_KEY`), Tavily (`TAVILY_API_KEY`) |
| Fetching | `fetcher="auto"`: httpx with an honest User-Agent; empty or 403 pages retried with Crawl4AI if installed; robots.txt never bypassed |
| Columns | Planner infers them; user can force `fields=[...]`, `FieldSpec`s or a pydantic model; the user wins |
| Strictness | Drop unproven rows by default; `strict=False` keeps them flagged. Topic check is opt-in (`topic_check=True`): it may drop off-topic rows, never adds |
| Conditions (2026-12-05) | Conditions in the request ("European companies") become `plan.filters`; they only drop rows and are judged on the value the page states (country "Canada" -> dropped; no country on the page -> dropped when strict, flagged when `strict=False`). Region words (European/европски, Asian, EU…) are detected from the query even if the LLM forgets them. An LLM filter is kept only if the request states it: a region it names, or a capitalised proper name written in the query after in/from/at/by… ("companies in Germany", "papers at NeurIPS"; not "Christmas movies"). qwen3:4b invented `category in [ui, combat, utility]` for WoW addons (41 rows dropped) and turned the topic into `description in ["developing quantum computers"]` (1 row left of 174) |
| Autonomous stop | `max_sources`, `max_iterations`, `target_rows`, `time_limit`, coverage gaps override an over-confident LLM |
| Language | Queries in Macedonian (any language) accepted; search adds local-language queries |
| Recipes | `products-release-dates`, `papers`, `companies`; `register_recipe()` for more |
| Output | Every run auto-saves `data.csv`, `data.json`, `report.md` to `output/<date>_<topic>/` (`autosave=False` to disable); `result.save("x.csv")` with a bare name also goes to `output/` |
| Speed (2026-12-03) | `speed="fast"` default (≤3 chunks/page, 30 min `time_limit`), `speed="thorough"` (≤8 chunks/page, no limit); explicit `time_limit` wins |
| License | MIT; respect robots.txt and rate-limit |

## Layout

```
datseekr/
  client.py             WebScout: public API (scrape / ascrape, sync works in Jupyter)
  agents/planner.py     query -> ResearchPlan (fields, dates, queries); heuristic fallback without LLM
  agents/researcher.py  ResearchEngine (the shared pipeline)
  agents/orchestrator.py AIResearchStrategy, AutonomousResearchStrategy
  agents/evaluator.py   gap evaluation for autonomous mode
  discovery/            search backends, source ranking
  scraping/             fetchers (httpx, Crawl4AI, auto), HTML->text, LLM extractor
  llm/                  BaseLLM, Ollama (with preflight check), OpenAI-compatible
  validation/           grounding validator, date parsing, dedup/merge
  schemas/              pydantic models, ResearchResult (exports, save, save_run)
  exporters/report.py   Markdown research report (built from run data, never by the LLM)
  recipes.py            optional presets
tests/                  offline tests with fake search, fetcher and LLM
examples/               phone_release_dates.py, quickstart.ipynb
output/                 run results (git-ignored)
```

## Setup on Martina's Mac (VS Code terminal, inside the `datseekr` folder)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # the "." matters: `pip install -e` alone fails
pytest                           # offline, no internet or Ollama needed
ollama pull qwen3:4b             # ~2.5 GB; Ollama app must be running
python examples/phone_release_dates.py
pip install -e ".[browser]" && crawl4ai-setup   # optional: real browser for 403 / JavaScript pages
```

## Troubleshooting (from the first real run, 2026-11-29)

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'datseekr'` in pytest | package not installed (`pip install -e` without `.`) | `pip install -e ".[dev]"`; pytest now also adds the repo root to the path |
| `zsh: command not found: ollama` | Ollama CLI not on PATH yet | open the Ollama app once (it installs the CLI) or a new terminal |
| `bind: address already in use` on `ollama serve` | Ollama app is already serving | nothing to do; don't run `ollama serve` |
| `Cannot reach Ollama` / `ollama list` empty | no model downloaded | `ollama pull qwen3:4b`; datseekr now stops before searching with a clear message |
| `model requires 16.9 GiB but only 11.3 GiB are available` | model too big for the Mac's memory | use `qwen3:4b` (or `qwen3:8b`); remove the big one with `ollama rm <name>` |
| `DNSError ... wt.wikipedia.org` | ddgs used region `wt-wt`, its Wikipedia engine took `wt` as a language | default region is now `us-en` |
| Many `HTTP 403` (Wikipedia etc.) | User-Agent looked like a disguised browser bot | honest UA with contact URL; install Crawl4AI for sites that block all scripts |
| Searches for "item release date …" returned video games | LLM was down, fallback plan used the whole query and `entity="item"` | fallback now extracts the topic ("smartphones commercially released") |
| Run takes 30–40 min, `Ollama timed out after 300s` on big tables (2026-11-30) | qwen3:4b writes long answers for 6000-char chunks | chunks are now 3500 chars; a chunk that times out (300 s) is split in half and retried. Keep ONE LLM call at a time on a laptop: 2 parallel calls made the 2026-11-30 run slower (60+ min, 12 timeouts) |
| Rows that are not the asked-for thing (GTA VI, GPT-6.2 from a tech-news page) | grounding only checks the quote is on the page | optional topic check (`topic_check=True`, OFF by default): one LLM call per page asks "is each item a <entity>?"; report lists every removed row. With qwen3:4b it removed 147 rows on 2026-12-03, incl. all 71 Wikipedia iPhones, ROG Phones, Galaxy S22: too unreliable on small models. Needs a better design before turning on by default |
| `Poco` and `POCO` as two spellings | casing from different pages | merge uses the most common spelling |
| Brand "iPhone"/"Galaxy S" instead of Apple/Samsung; "Motorola Mobility" vs "Motorola"; several models in one row | small model copies product lines and grouped lines | prompt asks for company names and one record per item; merge unifies company suffixes (Inc, Mobility, Electronics…) on the first key field only |
| DuckDuckGo `No results found` | ddgs `backend="auto"` returns nothing for queries other engines answer | empty result is retried with `backend="yahoo,brave,startpage"` (ddgs has no google backend on the Mac), then with a short query (topic + year) |
| `speed="fast"` run took 44 min despite the 30 min limit (2026-12-03) | pages are queued together, the deadline was checked only when queued | extractor checks the deadline when each chunk's turn comes; `metadata["chunks_skipped_time_limit"]` |
| 95 rows like brand "AEG" + model "AEG" from "List of mobile phone brands" | a list of groups, not items | validator drops rows whose key fields are all the same name (`dropped_key_repeated`) |
| brand "iPhone"/"Galaxy S" + model "12"/"S20" (mobileburn.com) | the page itself groups by product line | merge relabels to "Apple"/"iPhone 12" ONLY when another scraped row already has that brand+model; otherwise left as is (never guessed from memory) |
| "Redmi K60/Pro", "Pixel 11 Series (Base, Pro, Pro XL)" in one row | page lists variants together | merge splits them into one row each (only versioned names with a digit; "K70/K70E" -> K70, K70E; names with "(…)", "AC/DC", "5/6", "Galaxy S26 Series" stay) |
| Dates like "March 11" (no year) | page omits the year | validator blanks non-dates (`values_removed_not_a_date`), row kept |
| Wall clock 50 min but `duration_s` 30 min (2026-12-03) | the Mac slept 20 min (lid closed on battery: `pmset -g log` "Clamshell Sleep"); `time.monotonic()`/`perf_counter()` on macOS do not count sleep; `caffeinate -i` does not stop lid-close sleep | duration and `time_limit` now use the wall clock (`time.time()`); for long runs keep the Mac on the charger with the lid open |
| "X Series" rows without a variant list stay as one row | page gives no model list | open |
| "European companies" returned US, Canadian, Chinese companies (2026-12-05) | conditions in the request were only used for searching | `plan.filters` + `validation/filters.py` after merge; report shows `dropped_filter_mismatch` / `dropped_filter_unknown` |
| Search ads as sources (`bing.com/aclick?...`) | ddgs returns ad redirects | ranker skips ad redirects (bing aclick, duckduckgo y.js, googleadservices, doubleclick) |
| "S Sparrow Quantum", "Q Quandela" (dealroom.co) | list page shows the first letter as an avatar | merge strips a single leading letter when the next word starts with it (first key field only) |
| "UK" and "United Kingdom" as two countries | pages spell countries differently | country column (`country`, `hq_country`, `headquarters`…) is written in one spelling (`validation/regions.py`) |
| "Bartender 4" / "Bartender4", "WeakAuras" / "WeakAuras 2" | spacing/punctuation differs between pages | spacing/case/punctuation variants are merged; names that differ by a word or number ("WeakAuras 2", "Details! Damage Meter") are NOT merged, because "iPhone 12" / "iPhone 12 Pro" must stay apart |
| WoW run chose `rating`, `user_reviews` (mixed "140 Downloads", "high", "9") | planner picked opinion columns | planner prompt asks for 3-6 plain facts and prefers `description` over rating/score/reviews unless the user asks |
| Sims 4 run (2026-12-05): author in `description`, patch status ("No word from the creator yet") in `author` | long tables are split into chunks; only the first chunk had the header row, so the model guessed the columns | every chunk that starts inside a table repeats the header line (and markdown `|---|`); chunks start on whole lines |
| "By TwistedMexiBetter Exceptions", "Oxford IonicsUnicorn" | neighbouring `<span>`/`<a>`/`<div>` elements were joined without a space | `html_to_text` adds a space before closing tags so elements stay separate |
| Invented year range 2020–2026 for "best Sims 4 mods" | planner's `start_year`/`end_year` were used without years in the request | date range only from years written in the request |
| 46 mods dropped ("missing identifying fields"), "Better Exceptions" twice | planner made `author` part of the row identity | author/creator/developer/publisher columns are never key fields |
| `download_count` 100% empty, `platform_link` 89% empty | planner picked columns pages do not state | planner prompt: no counts or link columns unless the user asks |
| "Career Mods", "CAS Mods", "Build Mode Mods" as rows (allgamemods.com) | category headings on a list page | validator drops a row whose name ends with the plural of the entity noun (`dropped_category_heading`) |
| "MC Command Center" / "MC Command Center (MCCC)", "Slice of Life" / "Slice of Life Mod" | pages add an abbreviation or the word "Mod" | with ONE key field, names equal after removing a trailing "(…)" and type words (mod, addon, plugin, the entity noun) are merged to the longer spelling; with brand + model they stay apart ("Note 13 5G (China)") |
| "Best Christmas movies": 0 rows (79 dropped as "condition not stated on the page") | qwen3:4b set `genre in ["Christmas"]`; "Christmas" is capitalised in the query so it passed | a name counts as a condition only after in/from/at/by/during/во/од/на/за ("companies in Germany", "papers at NeurIPS"), not when it is part of the topic |
| Electric cars named "Luxembourg", "Switzerland" (sales-by-country table) | rows from a per-country table | validator drops rows whose name is only a country/region (`dropped_place_name`) unless one row is a country/city/region |
| "Home Alone 2003", "Klaus 2003" (Christmas films) | "2003" was on the page for another film; a value anywhere on the page counted as grounded | short numbers (years, scores, times, "512 GB") must be in the evidence quote or within 250 characters of the row's name on the page |
| "Electric cars sold in Europe": 95 cars dropped as "no country"; "telecom companies in South Africa": 47 dropped | pages list items without a country per row | a region/country condition also holds when the page's own title or address names it and no other place ("Best-selling EVs in Europe", `/south-africa/`); report: `kept_filter_from_page_title` |
| "The table shows 25 of the 322 telecom companies…" as the description of 13 companies | one sentence about the page copied into every row | a long string value given by one page to 5+ different items, not naming the item, is blanked (`values_removed_page_boilerplate`) |
| website "vidaecaffe.\n**\n**" | markdown leftovers in values | `_clean_value` strips `**`/`__`, collapses whitespace |
| website "siemens.", "telkom." (companydata.com) | the page shows a shortened link text | link columns (type url, or names ending in url/link/website/homepage) keep only values that look like a web address (`values_removed_not_a_link`) |
| ZA release dates (2026-12-17): pre-order, promotion ("on promotion from August 13"), "requires iOS 18" dates used as release dates | only the date string was checked for "expected"/"pre-order" | `validation/date_context.py`: for release/launch/availability date columns the words around the date are checked without the LLM (whole sentence if it has one date, else only the date's clause, so "pre-orders 3 Feb, with sales from 14 Feb" keeps 14 Feb); value blanked, row kept (`values_removed_date_preorder/promotion/software/not_released`) |
| "in South Africa": no filter, GSMArena global 3 Feb won over 14 Feb in ZA; "South African": whole Africa region, 14 of 21 rows dropped | countries in the request were not detected; "african" matched inside "south african" | `countries_in_query` ("in/from <country>", country adjectives incl. Macedonian "Јужна Африка"); country beats region; a `country` column is added when the planner has no place column (not when the user/recipe chose columns); for release-date plans the place filter runs per page BEFORE merge, so a page that does not prove the country cannot give the date; a country web domain (`.co.za`) and an evidence quote that names only the requested country count as proof (`kept_filter_from_evidence`) |
| Galaxy S23 and S23+ (Redmi Note 13 Pro / Pro+) merged into one row | `norm`/`_compact` dropped "+" | "+" is the word "plus" everywhere: "S23+" = "S23 Plus" ≠ "S23"; "S23+" is no longer grounded by a page that only says "S23" |
| "Starting August 13" (no year) blanked | no year on the page | `Page.published` from meta tags / JSON-LD / dated URL (`scraping/published.py`); the year puts the date between 90 days before and ~9 months after publication (`values_year_from_publish_date`); a year the LLM added is accepted only if it is that year; no publish date -> still blanked |
| `DependencyWarning: SOCKS support …` | harmless urllib3 warning (a SOCKS proxy is configured in the environment) | ignore, or `pip install pysocks` |

## Working rules for Claude

- Agree on a plan with Martina before large changes; she prefers a short recap first.
- Every behaviour change gets an offline test (fakes in `tests/conftest.py`). Run `pytest`.
- Real runs (network + Ollama) happen on Martina's Mac; benchmark with phones, papers and companies so
  the core stays general.
- Work on a branch and open a PR; never push to `main` directly after the initial commit.
- Keep the research report generated from run data, never written by the LLM.
