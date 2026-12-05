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
