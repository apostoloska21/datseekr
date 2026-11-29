import httpx
import pytest
from pydantic import BaseModel, Field

from datseekr import WebScout
from datseekr.discovery.search import BraveSearch, TavilySearch, get_search
from datseekr.recipes import Recipe, get_recipe, list_recipes, register_recipe
from datseekr.schemas.models import FieldSpec, Page
from datseekr.scraping.crawler import AutoFetcher, BaseFetcher, EmptyPage, FetchBlocked, FetchError
from tests.conftest import TODAY, FakeFetcher, FakeLLM, FakeSearch
from tests.test_pipeline import QUERY, make, models


def test_strict_false_keeps_unverified_rows():
    strict = make("ai").scrape(QUERY)
    loose = make("ai", strict=False).scrape(QUERY)
    assert ("Samsung", "Galaxy Z Fold 2") not in models(strict)
    fold = next(r for r in loose.data if r["model"] == "Galaxy Z Fold 2")
    assert fold["verified"] is False
    assert all(r["verified"] for r in strict.data)
    # strict=False keeps a value that is not on the page, but flags the row
    iphone15 = next(r for r in loose.data if r["model"] == "iPhone 15")
    assert iphone15["release_country"] == "Japan" and iphone15["verified"] is False
    assert loose.metadata["validation"]["kept_unverified"] >= 2
    assert "verified" in loose.to_dataframe().columns


def test_recipe_sets_columns_and_rules():
    plan_without_rules = {"intent": "x", "entity": "product", "fields": [{"name": "name", "description": "",
                          "type": "string"}], "key_fields": ["name"], "search_queries": ["samsung phones"]}
    result = make("ai", llm=FakeLLM(plan=plan_without_rules)).scrape(QUERY, recipe="products-release-dates")
    p = result.plan
    assert p.field_names == ["brand", "model", "announcement_date", "release_date", "release_country"]
    assert p.key_fields == ["brand", "model"] and p.date_field == "release_date"
    assert p.exclude_future is True and p.coverage_field == "brand"
    assert "gsmarena.com" in p.preferred_domains
    assert result.metadata["recipe"] == "products-release-dates"
    assert ("Samsung", "Galaxy S27") not in models(result)  # future/expected rule from the recipe


def test_recipe_registry():
    assert {"products-release-dates", "papers", "companies"} <= set(list_recipes())
    custom = register_recipe(Recipe(name="mine", description="d", fields=[FieldSpec(name="a")], key_fields=["a"]))
    assert get_recipe("mine") is custom
    with pytest.raises(ValueError, match="Available"):
        get_recipe("nope")


def test_pydantic_schema_as_fields():
    class Phone(BaseModel):
        brand: str
        model: str = Field(description="model name")
        release_date: str | None = None

    result = make("ai").scrape(QUERY, fields=Phone)
    assert result.plan.field_names == ["brand", "model", "release_date"]
    assert result.plan.field("release_date").type == "date"
    assert result.plan.key_fields == ["brand", "model"]
    assert set(result.data[0]) >= {"brand", "model", "release_date"}


def test_time_limit_stops_autonomous_early():
    llm = FakeLLM(evaluations=[{"sufficient": False, "reasoning": "more", "missing": [],
                                "new_queries": ["xiaomi phones"]}])
    result = make("autonomous", llm=llm).scrape(QUERY, time_limit=0.000001, max_iterations=4)
    assert result.metadata["time_limit_hit"] is True
    assert result.metadata["iterations"] == 1
    assert any(s.status == "skipped" for s in result.sources)


class _Static(BaseFetcher):
    def __init__(self, behaviour):
        super().__init__()
        self.behaviour, self.calls = behaviour, []

    async def afetch(self, url):
        self.calls.append(url)
        b = self.behaviour.get(url)
        if isinstance(b, Exception):
            raise b
        return Page(url=url, text=b)


async def test_auto_fetcher_falls_back_to_browser_only_when_useful():
    primary = _Static({"js": EmptyPage("empty"), "forbidden": FetchError("HTTP 403"), "robots": FetchBlocked("no"),
                       "gone": FetchError("HTTP 404"), "ok": "plain text"})
    browser = _Static({"js": "rendered", "forbidden": "rendered too"})
    f = AutoFetcher(primary=primary, browser=browser)
    assert (await f.afetch("ok")).text == "plain text"
    assert (await f.afetch("js")).text == "rendered"
    assert (await f.afetch("forbidden")).text == "rendered too"
    with pytest.raises(FetchBlocked):
        await f.afetch("robots")  # robots.txt is never bypassed
    with pytest.raises(FetchError, match="404"):
        await f.afetch("gone")
    assert browser.calls == ["js", "forbidden"]


async def test_brave_and_tavily_backends():
    def handler(request: httpx.Request):
        if "brave" in request.url.host:
            assert request.headers["X-Subscription-Token"] == "k1"
            return httpx.Response(200, json={"web": {"results": [{"url": "https://a.com", "title": "A",
                                                                   "description": "d"}]}})
        assert request.headers["Authorization"] == "Bearer k2"
        return httpx.Response(200, json={"results": [{"url": "https://b.com", "title": "B", "content": "c"}]})

    t = httpx.MockTransport(handler)
    brave = await BraveSearch(api_key="k1", transport=t).asearch("q")
    tavily = await TavilySearch(api_key="k2", transport=t).asearch("q")
    assert brave[0].url == "https://a.com" and brave[0].snippet == "d"
    assert tavily[0].url == "https://b.com" and tavily[0].snippet == "c"


def test_keyed_search_needs_key(monkeypatch):
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="BRAVE_API_KEY"):
        get_search("brave")
    monkeypatch.setenv("TAVILY_API_KEY", "x")
    assert isinstance(get_search("tavily"), TavilySearch)


def test_default_fetcher_is_auto():
    scout = WebScout(llm=FakeLLM())
    assert scout._fetcher == "auto"


def test_autosave_writes_run_folder(tmp_path):
    result = make("ai").scrape(QUERY)
    assert result.run_dir is not None and result.run_dir.parent.name == "output"
    assert {p.name for p in result.run_dir.iterdir()} == {"data.csv", "data.json", "report.md"}
    path = result.save("phones.csv")
    assert path.resolve() == tmp_path.resolve() / "output" / "phones.csv" and path.exists()
    no_save = make("ai", autosave=False).scrape(QUERY)
    assert no_save.run_dir is None


async def test_ollama_preflight_messages():
    from datseekr.llm import OllamaLLM
    from datseekr.llm.base import LLMError

    def tags(models):
        return httpx.MockTransport(lambda r: httpx.Response(200, json={"models": [{"name": m} for m in models]}))

    await OllamaLLM("qwen3:4b", transport=tags(["qwen3:4b"])).acheck()
    await OllamaLLM("llama3", transport=tags(["llama3:latest"])).acheck()
    with pytest.raises(LLMError, match="ollama pull qwen3:4b"):
        await OllamaLLM("qwen3:4b", transport=tags([])).acheck()

    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="not running"):
        await OllamaLLM("qwen3:4b", transport=httpx.MockTransport(down)).acheck()


def test_scrape_stops_early_when_llm_unavailable():
    from datseekr.llm.base import LLMError

    class Down(FakeLLM):
        async def acheck(self):
            raise LLMError("Ollama is not running")

    search = FakeSearch()
    with pytest.raises(LLMError, match="not running"):
        WebScout(llm=Down(), search=search, fetcher=FakeFetcher(), today=TODAY).scrape(QUERY)
    assert search.queries == []  # nothing searched or scraped


def test_fallback_plan_uses_short_topic():
    from datseekr.agents.planner import Planner

    plan = Planner(FakeLLM()).fallback(QUERY, ["brand", "model", "release_date"])
    assert plan.entity == "smartphones commercially released"
    assert plan.search_queries[0] == "smartphones commercially released 2020-2026 list"
    assert "smartphones commercially released 2021 list" in plan.search_queries


def test_ddg_region_is_valid_language():
    from datseekr.discovery.search import DuckDuckGoSearch

    assert DuckDuckGoSearch().region.split("-")[1] == "en"
