"""Benchmark #1: smartphones commercially released 2020-2026.

Requirements:
    pip install -e .            # from the repo root
    ollama pull qwen3:4b        # and keep `ollama serve` running
Run:
    python examples/phone_release_dates.py
"""

from datseekr import WebScout

QUERY = """
Find smartphones commercially released between 2020 and 2026.
Extract brand, model, announcement date, commercial release date and release country.
"""

scout = WebScout(
    mode="autonomous",          # or "ai" for a single, faster pass
    llm="ollama",
    model="qwen3:4b",
    preferred_domains=["gsmarena.com", "wikipedia.org", "phonearena.com"],
    verbose=True,
)

result = scout.scrape(
    query=QUERY,
    recipe="products-release-dates",   # columns + "already released only" rule
    max_sources=30,
    max_iterations=4,
    output="csv",
)

print(result)                       # ResearchResult(rows=..., sources_used=...)
print(result.to_dataframe().head(20))
print(result.research_report)

result.save("phone_release_dates.csv")      # data + source_url + evidence per row
result.save("phone_release_dates.json")     # data + sources + plan + metadata
result.save("phone_release_dates_report.md", format="markdown")
