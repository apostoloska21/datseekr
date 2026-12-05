"""Conditions from the request ("European ...") and name cleanup, from the 2026-12-05 general tests."""

from datseekr import WebScout
from datseekr.agents.planner import Planner, resolve_filters
from datseekr.recipes import apply_overrides, get_recipe
from datseekr.schemas.models import FieldFilter, FieldSpec, ResearchPlan
from datseekr.validation.deduplication import merge_records, strip_icon_letter
from datseekr.validation.filters import apply_filters
from datseekr.validation.regions import canonical_country, countries_in, regions_in_query
from tests import conftest
from tests.conftest import TODAY, FakeFetcher, FakeLLM, FakeSearch


def _plan(fields, keys, filters=()):
    return ResearchPlan(intent="x", entity="company", fields=[FieldSpec(name=f) for f in fields],
                        key_fields=keys, filters=list(filters))


EUROPE = FieldFilter(field="country", values=["Europe"])
COMPANIES = _plan(["company", "country", "focus"], ["company"], [EUROPE])


def _row(company, country=None, **kw):
    return {"company": company, "country": country, "focus": None, "source_url": "u", "evidence": "e",
            "verified": True, **kw}


# ------------------------------------------------------------------ regions

def test_country_aliases_and_free_text():
    assert canonical_country("UK") == canonical_country("United Kingdom") == "United Kingdom"
    assert canonical_country("U.S.A.") == "United States"
    assert canonical_country("Chicago, IL") is None
    assert countries_in("Bangalore, IND, US") == {"India", "United States"}
    assert countries_in("made by us") == set()  # lowercase "us" is a word, not a country


def test_region_words_in_query_any_language():
    assert regions_in_query("Find European companies developing quantum computers") == ["europe"]
    assert regions_in_query("Најди европски компании за квантни компјутери") == ["europe"]
    assert regions_in_query("Recent papers on retrieval-augmented generation") == []


# ------------------------------------------------------------------ filters

def test_filter_keeps_only_matching_country_strict():
    rows = [_row("Sparrow Quantum", "Denmark"), _row("Riverlane", "UK"), _row("D-Wave", "Canada"),
            _row("Diraq", "Australia"), _row("Mystery Co"), _row("Chicago Labs", "Chicago, IL"),
            _row("EuroQ", "Europe")]
    kept, report = apply_filters(rows, COMPANIES)
    assert [r["company"] for r in kept] == ["Sparrow Quantum", "Riverlane", "EuroQ"]
    assert report == {"dropped_filter_mismatch": 2, "dropped_filter_unknown": 2}


def test_filter_unknown_kept_unverified_when_not_strict():
    kept, report = apply_filters([_row("Mystery Co"), _row("D-Wave", "Canada")], COMPANIES, strict=False)
    assert [(r["company"], r["verified"]) for r in kept] == [("Mystery Co", False)]
    assert report == {"dropped_filter_mismatch": 1, "kept_filter_unknown": 1}


def test_filter_with_plain_values():
    plan = _plan(["title", "venue"], ["title"], [FieldFilter(field="venue", values=["NeurIPS"])])
    rows = [{"title": "A", "venue": "NeurIPS 2024"}, {"title": "B", "venue": "ICML 2024"}]
    kept, _ = apply_filters(rows, plan)
    assert [r["title"] for r in kept] == ["A"]


def test_no_filters_no_change():
    rows = [_row("D-Wave", "Canada")]
    assert apply_filters(rows, _plan(["company", "country"], ["company"])) == (rows, {})


def test_resolve_filters_adds_region_from_query_and_drops_unknown_fields():
    plan = _plan(["company", "country", "focus"], ["company"], [FieldFilter(field="hq", values=["x"])])
    out = resolve_filters(plan, "Find European companies developing quantum computers")
    assert out.filters == [FieldFilter(field="country", values=["europe"])]
    assert resolve_filters(plan, "Find companies developing quantum computers").filters == []
    # a filter the LLM set on the place column is kept when the request states it
    llm = _plan(["company", "country"], ["company"], [FieldFilter(field="country", values=["Germany"])])
    assert resolve_filters(llm, "Quantum companies in Germany").filters == llm.filters


def test_invented_llm_filters_are_ignored():
    """WoW run 2026-12-05: qwen3:4b added category in [ui, combat, utility] and dropped 41 addons."""
    plan = _plan(["name", "description", "category"], ["name"],
                 [FieldFilter(field="category", values=["ui", "combat", "utility"])])
    assert resolve_filters(plan, "Best World of Warcraft addons for mage players").filters == []
    stated = _plan(["title", "venue"], ["title"], [FieldFilter(field="venue", values=["NeurIPS", "ICML"])])
    assert resolve_filters(stated, "RAG papers at NeurIPS 2024").filters == stated.filters
    europe = _plan(["company", "country"], ["company"], [EUROPE])
    assert resolve_filters(europe, "Find European companies").filters == [EUROPE]


def test_planner_reads_filters_and_recipe_keeps_them():
    data = {"intent": "x", "entity": "company", "key_fields": ["company"], "search_queries": ["q"],
            "fields": [{"name": "company", "description": "", "type": "string"},
                       {"name": "country", "description": "", "type": "string"}],
            "filters": [{"field": "Country", "values": ["Europe"]}, {"field": "nope", "values": ["x"]}]}
    plan = Planner(FakeLLM())._build("European companies", None, data)
    assert plan.filters == [EUROPE]
    plan = apply_overrides(plan, None, get_recipe("companies"))
    assert resolve_filters(plan, "European companies").filters == [EUROPE]


# ------------------------------------------------------------------ names

def test_icon_letter_is_stripped_only_when_it_repeats():
    assert strip_icon_letter("S Sparrow Quantum") == "Sparrow Quantum"
    assert strip_icon_letter("K KETS") == "KETS"
    assert strip_icon_letter("A A Milne") == "A A Milne"
    assert strip_icon_letter("X Series") == "X Series"
    assert strip_icon_letter("Q-CTRL") == "Q-CTRL"


def test_merge_cleans_names_and_countries():
    plan = _plan(["company", "country", "focus"], ["company"])
    rows = merge_records([_row("S Sparrow Quantum", "Denmark", source_url="a"),
                          _row("Sparrow Quantum", "Denmark", source_url="b"),
                          _row("Riverlane", "UK"), _row("Phasecraft", "United Kingdom")], plan)
    by = {r["company"]: r for r in rows}
    assert set(by) == {"Sparrow Quantum", "Riverlane", "Phasecraft"}
    assert by["Sparrow Quantum"]["n_sources"] == 2
    assert {r["country"] for r in rows} == {"Denmark", "United Kingdom"}


def test_merge_unifies_spacing_but_not_different_models():
    plan = _plan(["name", "description"], ["name"])
    rows = merge_records([{"name": "Bartender 4", "source_url": "a", "evidence": "e"},
                          {"name": "Bartender4", "source_url": "b", "evidence": "e"},
                          {"name": "Bartender4", "source_url": "c", "evidence": "e"},
                          {"name": "iPhone 12", "source_url": "a", "evidence": "e"},
                          {"name": "iPhone 12 Pro", "source_url": "a", "evidence": "e"}], plan)
    assert sorted(r["name"] for r in rows) == ["Bartender4", "iPhone 12", "iPhone 12 Pro"]


# ------------------------------------------------------------------ end to end

QC_URL = "https://example-quantum.com/list"
QC_TEXT = ("Quantum computing companies\nCompany | Country | Focus\n"
           "S Sparrow Quantum | Denmark | photon sources\nRiverlane | UK | error correction\n"
           "D-Wave | Canada | annealing\nMystery Qubits | | software\n" + "Filler about qubits. " * 20)
QC_RECORDS = [
    {"company": "S Sparrow Quantum", "country": "Denmark", "focus": "photon sources",
     "evidence": "S Sparrow Quantum | Denmark | photon sources"},
    {"company": "Riverlane", "country": "UK", "focus": "error correction",
     "evidence": "Riverlane | UK | error correction"},
    {"company": "D-Wave", "country": "Canada", "focus": "annealing", "evidence": "D-Wave | Canada | annealing"},
    {"company": "Mystery Qubits", "country": None, "focus": "software", "evidence": "Mystery Qubits | | software"},
]
QC_PLAN = {"intent": "European quantum companies", "entity": "quantum computing company",
           "fields": [{"name": "company", "description": "", "type": "string"},
                      {"name": "country", "description": "", "type": "string"},
                      {"name": "focus", "description": "", "type": "string"}],
           "key_fields": ["company"], "search_queries": ["quantum computing companies list"]}


def test_european_companies_end_to_end(monkeypatch):
    monkeypatch.setitem(conftest.PAGES, QC_URL, ("Quantum companies", QC_TEXT))
    monkeypatch.setitem(conftest.EXTRACTIONS, "example-quantum", QC_RECORDS)
    monkeypatch.setitem(conftest.SEARCH_INDEX, "quantum", [QC_URL])
    scout = WebScout(mode="ai", llm=FakeLLM(plan=QC_PLAN), search=FakeSearch(), fetcher=FakeFetcher(), today=TODAY)
    result = scout.scrape("Find European companies developing quantum computers")
    got = {(r["company"], r["country"]) for r in result.data}
    assert got == {("Sparrow Quantum", "Denmark"), ("Riverlane", "United Kingdom")}
    v = result.metadata["validation"]
    assert v["dropped_filter_mismatch"] == 1 and v["dropped_filter_unknown"] == 1
    assert "Condition: `country` in europe" in result.research_report
    assert "not in Europe" in result.research_report


def test_topic_phrase_on_free_text_field_is_not_a_condition():
    # 2026-12-05 Jupyter run: qwen3:4b added description in ["developing quantum computers"],
    # which dropped 108 of 109 rows.
    q = "Find European companies developing quantum computers"
    plan = _plan(["name", "country", "description"], ["name"],
                 [FieldFilter(field="description", values=["developing quantum computers"]),
                  FieldFilter(field="country", values=["Europe"])])
    assert [f.field for f in resolve_filters(plan, q).filters] == ["country"]
    phrase = _plan(["name", "category"], ["name"],
                   [FieldFilter(field="category", values=["developing quantum computers"])])
    assert resolve_filters(phrase, q).filters == []


def test_search_ads_are_not_sources():
    from datseekr.discovery.source_ranker import SourceRanker
    from datseekr.schemas.models import SearchResult
    hits = [SearchResult(url="https://bing.com/aclick?ld=abc&u=xyz", title="Quantum ad"),
            SearchResult(url="https://dealroom.co/lists/quantum-computing-startups-europe", title="Quantum")]
    out = SourceRanker().rank(hits, COMPANIES)
    assert [s.url for s in out] == ["https://dealroom.co/lists/quantum-computing-startups-europe"]
