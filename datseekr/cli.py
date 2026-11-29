"""Command line: datseekr "query" --mode autonomous -o phones.csv"""

from __future__ import annotations

import argparse
import sys

from .client import WebScout


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="datseekr", description="Web research: search, scrape, extract.")
    p.add_argument("query")
    p.add_argument("--mode", choices=["ai", "autonomous"], default="ai")
    p.add_argument("--llm", default="ollama")
    p.add_argument("--model", default="qwen3:4b")
    p.add_argument("--fields", help="comma-separated output columns, e.g. brand,model,release_date")
    p.add_argument("--max-sources", type=int, default=20)
    p.add_argument("--max-iterations", type=int, default=4)
    p.add_argument("--recipe", help="products-release-dates, papers, companies")
    p.add_argument("--time-limit", type=float, help="seconds")
    p.add_argument("--keep-unverified", action="store_true", help="strict=False: keep rows without proof, flagged")
    p.add_argument("--fetcher", default="auto", help="auto (default), httpx or crawl4ai")
    p.add_argument("--search", default="duckduckgo", help="duckduckgo (default), searxng, brave, tavily")
    p.add_argument("-o", "--output", default="datseekr_results.csv", help=".csv, .json, .md, .xlsx")
    p.add_argument("--report", help="also save the research report (.md)")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    scout = WebScout(mode=a.mode, llm=a.llm, model=a.model, search=a.search, fetcher=a.fetcher,
                     max_iterations=a.max_iterations, strict=not a.keep_unverified, verbose=a.verbose)
    fields = [f.strip() for f in a.fields.split(",")] if a.fields else None
    result = scout.scrape(a.query, max_sources=a.max_sources, fields=fields, recipe=a.recipe,
                          time_limit=a.time_limit)
    path = result.save(a.output)
    if a.report:
        result.save(a.report, format="markdown")
    print(f"{len(result)} rows from {sum(1 for s in result.sources if s.records_kept)} sources -> {path}")
    return 0 if len(result) else 1


if __name__ == "__main__":
    sys.exit(main())
