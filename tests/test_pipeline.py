import asyncio

import pandas as pd
import pytest

from datseekr import ResearchResult, WebScout
from tests.conftest import TODAY, FakeFetcher, FakeLLM, FakeSearch

QUERY = """
Find smartphones commercially released between 2020 and 2026.
Extract brand, model, announcement date, commercial release date and release country.
"""


def make(mode="ai", llm=None, **kw):
    return WebScout(mode=mode, llm=llm or FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher(), today=TODAY, **kw)


def models(result):
    return {(r["brand"], r["model"]) for r in result.data}


def test_ai_mode_single_pass_grounded():
    scout = make("ai")
    result = scout.scrape(QUERY, max_sources=10)
    assert isinstance(result, ResearchResult)
    assert result.metadata["mode"] == "ai" and result.metadata["iterations"] == 1
    got = models(result)
    assert ("Samsung", "Galaxy S21") in got and ("Apple", "iPhone 12") in got
    # hallucinated row (not on page), future "Exp. release" row and 2007 row are gone
    assert ("Samsung", "Galaxy Z Fold 2") not in got
    assert ("Samsung", "Galaxy S27") not in got
    assert ("Apple", "iPhone") not in got
    v = result.metadata["validation"]
    assert v["dropped_ungrounded_evidence"] == 1
    assert v["dropped_not_yet_released"] == 1
    assert v["dropped_out_of_date_range"] == 1
    # value-level grounding: "Japan" is not on the page -> removed, row kept
    iphone15 = next(r for r in result.data if r["model"] == "iPhone 15")
    assert iphone15["release_country"] is None
    assert iphone15["release_date"] == "2023-09-22"
    # social/video sources are never scraped
    assert all("youtube" not in s.url for s in result.sources)


def test_every_row_has_source_evidence():
    result = make("ai").scrape(QUERY)
    for row in result.data:
        assert row["source_url"].startswith("https://")
        assert row["evidence"]
        assert row["n_sources"] == len(row["sources"]) >= 1


def test_autonomous_fills_coverage_gaps():
    llm = FakeLLM(evaluations=[
        {"sufficient": True, "reasoning": "only Samsung and Apple", "missing": [],
         "new_queries": ["xiaomi smartphone release dates"]},
        {"sufficient": False, "reasoning": "Google missing", "missing": ["Google"],
         "new_queries": ["google pixel release dates"]},
    ])
    ai = make("ai", llm=FakeLLM()).scrape(QUERY, max_sources=20)
    auto = make("autonomous", llm=llm).scrape(QUERY, max_sources=20, max_iterations=4)
    assert {b for b, _ in models(ai)} == {"Samsung", "Apple"}
    brands = {b for b, _ in models(auto)}
    assert {"Samsung", "Apple", "Xiaomi", "Google"} <= brands
    assert auto.metadata["iterations"] >= 2
    # LLM said "sufficient" in iteration 1 but heuristic gaps (Xiaomi, Google missing) overrode it
    first_eval = auto.metadata["iteration_log"][0]["evaluation"]
    assert first_eval["sufficient"] is False
    # Galaxy S21 seen on two sites -> merged into one row with two sources
    s21 = next(r for r in auto.data if r["model"] == "Galaxy S21")
    assert s21["n_sources"] == 2


def test_class_level_scrape_and_output_format(monkeypatch, tmp_path):
    monkeypatch.setattr("datseekr.client.get_llm", lambda *a, **k: FakeLLM())
    result = WebScout.scrape(QUERY, mode="autonomous", output="csv", search=FakeSearch(), fetcher=FakeFetcher(),
                             today=TODAY)
    assert result.metadata["mode"] == "autonomous"
    assert result.output == "csv"
    path = result.save(tmp_path / "phone_release_dates")
    assert path.suffix == ".csv"
    df = pd.read_csv(path)
    assert {"brand", "model", "release_date", "source_url", "evidence"} <= set(df.columns)


async def test_ascrape_async():
    result = await make("ai").ascrape(QUERY, mode="autonomous")
    assert len(result) >= 4


async def test_sync_scrape_inside_running_loop():
    # Jupyter runs an event loop; scrape() must still work there.
    result = make("ai").scrape(QUERY)
    assert len(result) > 0


def test_failed_fetch_is_reported_not_fatal():
    class S(FakeSearch):
        async def asearch(self, query, max_results=10):
            res = await super().asearch(query + " broken", max_results)
            return res

    scout = WebScout(mode="ai", llm=FakeLLM(), search=S(), fetcher=FakeFetcher(), today=TODAY)
    result = scout.scrape(QUERY)
    failed = [s for s in result.sources if s.status == "failed"]
    assert failed and "503" in failed[0].error
    assert "could not be read" in result.research_report


def test_report_and_exports():
    result = make("ai").scrape(QUERY)
    rep = result.research_report
    assert "# datseekr research report" in rep and "## Sources" in rep
    assert result.to_json().startswith("[")
    full = result.to_json(include_metadata=True)
    assert '"sources"' in full and '"plan"' in full
    df = result.to_dataframe()
    assert list(df.columns)[:5] == ["brand", "model", "announcement_date", "release_date", "release_country"]
    assert isinstance(result.export("dataframe"), pd.DataFrame)
    assert "brand,model" in result.to_csv()
    assert "ResearchResult(rows=" in repr(result)


def test_user_fields_override_plan():
    result = make("ai").scrape(QUERY, fields=["brand", "model", "release_date"])
    assert result.plan.field_names == ["brand", "model", "release_date"]
    assert set(result.data[0]) >= {"brand", "model", "release_date"}
    assert "release_country" not in result.data[0]


def test_planner_fallback_when_llm_broken():
    class Broken(FakeLLM):
        async def acomplete(self, prompt, *, system=None, json_schema=None):
            if "planning module" in (system or ""):
                return "sorry I cannot"
            return await super().acomplete(prompt, system=system, json_schema=json_schema)

    result = make("ai", llm=Broken()).scrape(QUERY, fields=["brand", "model", "release_date"])
    assert result.plan.date_range == (2020, 2026)
    assert result.plan.exclude_future is True


def test_invalid_mode():
    with pytest.raises(ValueError):
        WebScout(mode="magic", llm=FakeLLM())
