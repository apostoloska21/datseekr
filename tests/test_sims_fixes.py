"""Fixes from the 2026-12-05 Jupyter run "Find best mods for Sims4" (lifesim.com table, card pages)."""

from datseekr.agents.planner import Planner
from datseekr.scraping.extractor import chunk_text, html_to_text
from tests.conftest import FakeLLM

HEADER = "| Mod | Creator | Latest version | Works with the latest patch? |"


def _table_page(n=150):
    rows = "\n".join(f"| Mod {i} | Creator {i} | June 2, 2025 | No word from the creator yet |" for i in range(n))
    return f"Intro text.\n\n{HEADER}\n|---|---|---|---|\n{rows}\n\nClosing text."


def test_every_chunk_inside_a_table_repeats_the_header():
    chunks = chunk_text(_table_page(), 1200)
    assert len(chunks) > 3
    for c in chunks[1:]:
        if "| Mod 1" in c:
            assert c.startswith(HEADER + "\n|---|"), c[:80]
    assert all(len(c) <= 1200 for c in chunks)


def test_chunks_start_on_whole_lines():
    for c in chunk_text(_table_page(), 1200)[1:]:
        first = c.split("\n", 1)[0]
        assert first.startswith("| Mod") or first == "Closing text." or first == ""


def test_text_without_tables_gets_no_header():
    text = "\n".join(f"Sentence number {i} about something." for i in range(400))
    assert all("|" not in c for c in chunk_text(text, 1000))


def test_neighbouring_elements_are_not_glued():
    html = ("<html><body><article><p>Intro text about mods for the game, long enough to be an article.</p>"
            "<a href='/x'><span>By TwistedMexi</span><span>Better Exceptions</span></a>"
            "<p>More text.</p></article></body></html>")
    _, text = html_to_text(html)
    assert "TwistedMexiBetter" not in text and "By TwistedMexi Better Exceptions" in text


def _plan_data(**kw):
    data = {"intent": "best Sims 4 mods", "entity": "sims4 mod",
            "fields": [{"name": n, "description": "", "type": t} for n, t in
                       [("name", "string"), ("author", "string"), ("release_date", "date")]],
            "key_fields": ["name", "author"], "date_field": "release_date",
            "start_year": 2020, "end_year": 2026, "search_queries": ["best sims 4 mods"]}
    data.update(kw)
    return data


def test_no_year_range_unless_the_request_writes_years():
    plan = Planner(FakeLLM())._build("Find best mods for Sims4", None, _plan_data())
    assert plan.date_range is None
    plan = Planner(FakeLLM())._build("Sims 4 mods released 2024-2026", None, _plan_data())
    assert plan.date_range == (2024, 2026)


def test_author_is_not_part_of_the_identity():
    plan = Planner(FakeLLM())._build("Find best mods for Sims4", None, _plan_data())
    assert plan.key_fields == ["name"]
    phones = _plan_data(fields=[{"name": "brand", "description": "", "type": "string"},
                                {"name": "model", "description": "", "type": "string"}],
                        key_fields=["brand", "model"])
    assert Planner(FakeLLM())._build("phones", None, phones).key_fields == ["brand", "model"]


# ------------------------------------------------------------------ second Sims 4 check (74 rows)

from datseekr.schemas.models import FieldSpec, Page, ResearchPlan  # noqa: E402
from datseekr.validation.deduplication import merge_records  # noqa: E402
from datseekr.validation.validator import Validator, is_category_name  # noqa: E402


def _mods_plan(keys=("name",)):
    return ResearchPlan(intent="best Sims 4 mods", entity="sims4 mod",
                        fields=[FieldSpec(name="name"), FieldSpec(name="description")], key_fields=list(keys))


def _rec(name, url="https://a.example/mods", desc=None):
    return {"name": name, "description": desc, "source_url": url, "evidence": name, "verified": True}


def test_short_and_long_names_of_one_mod_are_merged():
    recs = [_rec("MC Command Center"), _rec("MC Command Center (MCCC)", "https://b.example"),
            _rec("Slice of Life"), _rec("Slice of Life Mod", "https://b.example"),
            _rec("T.O.O.L."), _rec("T.O.O.L. (Takes Objects Off Lot)", "https://b.example"),
            _rec("WeakAuras"), _rec("WeakAuras 2", "https://b.example")]
    rows = merge_records(recs, _mods_plan())
    names = sorted(r["name"] for r in rows)
    assert names == ["MC Command Center (MCCC)", "Slice of Life Mod", "T.O.O.L. (Takes Objects Off Lot)",
                     "WeakAuras", "WeakAuras 2"]
    assert all(r["n_sources"] == 2 for r in rows if not r["name"].startswith("WeakAuras"))


def test_bracket_variants_stay_apart_with_two_key_fields():
    plan = ResearchPlan(intent="phones", entity="smartphone model",
                        fields=[FieldSpec(name="brand"), FieldSpec(name="model")], key_fields=["brand", "model"])
    recs = [{"brand": "Xiaomi", "model": "Redmi Note 13 5G", "source_url": "u", "evidence": "x"},
            {"brand": "Xiaomi", "model": "Redmi Note 13 5G (China)", "source_url": "u", "evidence": "x"}]
    assert len(merge_records(recs, plan)) == 2


def test_category_headings_are_not_items():
    assert is_category_name("Career Mods", "sims4 mod")
    assert is_category_name("Build Mode Mods", "Sims 4 mod")
    assert not is_category_name("Slice of Life Mod", "sims4 mod")
    assert not is_category_name("Mods", "sims4 mod")
    assert is_category_name("Quantum Companies", "quantum computing company")
    page = Page(url="https://a.example/mods", text="Career Mods\nSlice of Life Mod adds emotions.")
    kept, report = Validator(_mods_plan()).validate(
        [_rec("Career Mods"), _rec("Slice of Life Mod", desc="adds emotions")], {page.url: page})
    assert [r["name"] for r in kept] == ["Slice of Life Mod"]
    assert report["dropped_category_heading"] == 1


# ------------------------------------------------------------------ 5 topics run (2026-12-05 evening)

from datseekr.agents.planner import resolve_filters  # noqa: E402
from datseekr.schemas.models import FieldFilter  # noqa: E402


def _films_plan(filters):
    return ResearchPlan(intent="x", entity="christmas movie", key_fields=["title"], filters=filters,
                        fields=[FieldSpec(name="title"), FieldSpec(name="genre"), FieldSpec(name="country")])


def test_a_name_that_is_part_of_the_topic_is_not_a_condition():
    # genre=Christmas dropped all 79 films: no page writes a genre column.
    plan = _films_plan([FieldFilter(field="genre", values=["Christmas"])])
    assert resolve_filters(plan, "Best Christmas movies of all time").filters == []


def test_a_name_after_in_from_at_is_a_condition():
    plan = _films_plan([FieldFilter(field="country", values=["Germany"])])
    assert resolve_filters(plan, "Christmas movies made in Germany").filters == plan.filters
    venue = ResearchPlan(intent="x", entity="paper", key_fields=["title"],
                         fields=[FieldSpec(name="title"), FieldSpec(name="venue")],
                         filters=[FieldFilter(field="venue", values=["NeurIPS"])])
    assert resolve_filters(venue, "RAG papers at NeurIPS 2024").filters == venue.filters
    assert resolve_filters(venue, "NeurIPS RAG papers").filters == []


def test_rows_named_after_a_country_are_not_items():
    plan = ResearchPlan(intent="x", entity="electric car model", key_fields=["model"],
                        fields=[FieldSpec(name="model"), FieldSpec(name="battery_range")])
    page = Page(url="https://a.example/ev", text="Luxembourg 1,204\nTesla Model Y 512 km range")
    recs = [{"model": "Luxembourg", "source_url": page.url, "evidence": "Luxembourg 1,204"},
            {"model": "Tesla Model Y", "source_url": page.url, "evidence": "Tesla Model Y 512 km range"}]
    kept, report = Validator(plan).validate(recs, {page.url: page})
    assert [r["model"] for r in kept] == ["Tesla Model Y"] and report["dropped_place_name"] == 1
    countries = ResearchPlan(intent="x", entity="country", key_fields=["name"], fields=[FieldSpec(name="name")])
    kept, _ = Validator(countries).validate([{"name": "Luxembourg", "source_url": page.url,
                                             "evidence": "Luxembourg 1,204"}], {page.url: page})
    assert len(kept) == 1
