"""Fixes from the 2026-12-17 test "commercial release dates in South Africa for mobile phones":
pre-order / promotion / software dates, South Africa as a country, '+' models, dates without a year."""

from datetime import date

from datseekr.agents.planner import resolve_filters
from datseekr.agents.researcher import ResearchEngine
from datseekr.schemas.models import FieldFilter, FieldSpec, Page, ResearchPlan
from datseekr.scraping.extractor import Extractor
from datseekr.scraping.published import published_date
from datseekr.validation.date_context import date_context_problem
from datseekr.validation.dates import month_day, year_from_published
from datseekr.validation.deduplication import merge_records
from datseekr.validation.filters import page_context, per_source
from datseekr.validation.regions import countries_in_query, domain_country, regions_in_query
from datseekr.validation.validator import Validator
from tests.conftest import TODAY, FakeFetcher, FakeLLM, FakeSearch

FIELDS = [FieldSpec(name="brand"), FieldSpec(name="model"), FieldSpec(name="release_date", type="date"),
          FieldSpec(name="country")]


def _plan(filters=()):
    return ResearchPlan(intent="x", entity="smartphone", fields=FIELDS, key_fields=["brand", "model"],
                        date_field="release_date", exclude_future=True, filters=list(filters))


def _rec(model, release, evidence, url, country=None, brand="Samsung"):
    return {"brand": brand, "model": model, "release_date": release, "country": country,
            "evidence": evidence, "source_url": url}


ZA_URL = "https://mybroadband.co.za/news/smartphones/samsung-galaxy-s25-launch.html"
ZA_TEXT = ("Samsung Galaxy S25 launch in South Africa. Pre-orders for the Galaxy S25 Ultra open on 3 February 2025, "
           "with general availability from 14 February 2025. From August 13, the Galaxy S23 is on promotion "
           "at R12,999. The new camera feature, available from September 16, requires iOS 18. "
           "Starting August 13 the Galaxy A16 is available at all Vodacom stores. " + "Filler. " * 30)
ZA_PAGE = Page(url=ZA_URL, title="Samsung Galaxy S25 launch", text=ZA_TEXT, published=date(2025, 8, 5))


# ------------------------------------------------------------------ 1. words around the date

def test_preorder_promotion_and_software_dates_are_not_release_dates():
    assert date_context_problem("3 February 2025", "Pre-orders for the Galaxy S25 Ultra open on 3 February 2025",
                                ZA_TEXT) == "preorder"
    # same sentence, other date: only the clause that holds the date counts
    assert date_context_problem("14 February 2025", "with general availability from 14 February 2025", ZA_TEXT) is None
    assert date_context_problem("2025-02-14", "general availability from 14 February 2025", ZA_TEXT) is None
    # the quote leaves out the date's sentence start: the page's sentence is read
    assert date_context_problem("August 13", "the Galaxy S23 is on promotion at R12,999", ZA_TEXT) == "promotion"
    assert date_context_problem("September 16", "available from September 16, requires iOS 18", ZA_TEXT) == "software"
    assert date_context_problem("20% off from 1 March 2024", "Galaxy S23 20% off from 1 March 2024") == "promotion"
    assert date_context_problem("31 January 2024", "Galaxy S24 | 31 January 2024 | South Africa",
                                "Galaxy S24 | 31 January 2024 | South Africa\nPre-orders closed") is None


def test_validator_blanks_preorder_and_promotion_dates_keeps_row():
    recs = [_rec("Galaxy S25 Ultra", "3 February 2025", "Pre-orders for the Galaxy S25 Ultra open on 3 February 2025", ZA_URL),
            _rec("Galaxy S25 Ultra", "14 February 2025", "with general availability from 14 February 2025", ZA_URL),
            _rec("Galaxy S23", "August 13", "From August 13, the Galaxy S23 is on promotion at R12,999", ZA_URL)]
    kept, report = Validator(_plan(), today=TODAY).validate(recs, {ZA_URL: ZA_PAGE})
    assert [(r["model"], r["release_date"]) for r in kept] == [
        ("Galaxy S25 Ultra", None), ("Galaxy S25 Ultra", "2025-02-14"), ("Galaxy S23", None)]
    assert report["values_removed_date_preorder"] == 1
    assert report["values_removed_date_promotion"] == 1


def test_announcement_dates_are_not_judged_as_release_dates():
    plan = ResearchPlan(intent="x", entity="smartphone", key_fields=["model"], date_field="announcement_date",
                        fields=[FieldSpec(name="model"), FieldSpec(name="announcement_date", type="date")])
    rec = {"model": "Galaxy S25 Ultra", "announcement_date": "3 February 2025", "source_url": ZA_URL,
           "evidence": "Pre-orders for the Galaxy S25 Ultra open on 3 February 2025"}
    kept, _ = Validator(plan, today=TODAY).validate([rec], {ZA_URL: ZA_PAGE})
    assert kept[0]["announcement_date"] == "2025-02-03"


# ------------------------------------------------------------------ 2. South Africa is a country

def test_south_africa_in_query_is_a_country_not_africa():
    assert countries_in_query("commercial release dates in South Africa for mobile phones") == ["South Africa"]
    assert countries_in_query("South African mobile phone release dates") == ["South Africa"]
    assert countries_in_query("датуми на издавање на мобилни телефони во Јужна Африка") == ["South Africa"]
    assert regions_in_query("South African mobile phone release dates") == []
    assert regions_in_query("African fintech startups") == ["africa"]
    assert countries_in_query("phones released in the UK and Germany") == ["United Kingdom", "Germany"]
    assert countries_in_query("Italian restaurants in London") == []  # London is the place, not Italy
    assert countries_in_query("made by us in us") == []


def test_resolve_filters_adds_country_and_drops_llm_africa():
    llm_africa = _plan([FieldFilter(field="country", values=["Africa"])])
    plan = resolve_filters(llm_africa, "South African mobile phone commercial release dates")
    assert plan.filters == [FieldFilter(field="country", values=["South Africa"])]
    no_filter = _plan()
    plan = resolve_filters(no_filter, "commercial release dates in South Africa for mobile phones")
    assert plan.filters == [FieldFilter(field="country", values=["South Africa"])]


def test_resolve_filters_adds_country_column_only_when_allowed():
    plan = ResearchPlan(intent="x", entity="smartphone", key_fields=["model"], date_field="release_date",
                        fields=[FieldSpec(name="model"), FieldSpec(name="release_date", type="date")])
    q = "commercial release dates in South Africa for mobile phones"
    assert resolve_filters(plan, q).filters == []  # user chose the columns: none added
    added = resolve_filters(plan, q, add_place_field=True)
    assert added.field_names == ["model", "release_date", "country"]
    assert added.filters == [FieldFilter(field="country", values=["South Africa"])]


def test_country_domain_counts_as_page_context():
    assert domain_country(ZA_URL) == "South Africa"
    assert domain_country("https://www.gsmarena.com/samsung_galaxy_s25_ultra-13322.php") is None
    assert domain_country("https://startup.io/x") is None
    assert "South Africa" in page_context("Galaxy S25 launch", ZA_URL)


def test_release_dates_filtered_per_page_before_merge():
    """GSMArena's global 3 February must not win over 14 February in South Africa."""
    gsm_url = "https://www.gsmarena.com/samsung_galaxy_s25_ultra-13322.php"
    gsm = Page(url=gsm_url, title="Samsung Galaxy S25 Ultra - Full phone specifications",
               text="Samsung Galaxy S25 Ultra. Status Available. Released 2025, February 03. " + "Spec. " * 40)
    other_url = "https://www.phonearena.com/news/galaxy-s25-ultra-release"
    other = Page(url=other_url, title="Galaxy S25 Ultra release",
                 text="Samsung: the Galaxy S25 Ultra was released on 3 February 2025. " + "News. " * 40)
    plan = _plan([FieldFilter(field="country", values=["South Africa"])])
    assert per_source(plan)
    engine = ResearchEngine(search=FakeSearch(), fetcher=FakeFetcher(), extractor=Extractor(FakeLLM()), today=TODAY)
    engine.pages = {gsm_url: gsm, other_url: other, ZA_URL: ZA_PAGE}
    engine.raw_records = [
        _rec("Galaxy S25 Ultra", "2025, February 03", "Released 2025, February 03", gsm_url),
        _rec("Galaxy S25 Ultra", "3 February 2025", "The Galaxy S25 Ultra was released on 3 February 2025", other_url),
        _rec("Galaxy S25 Ultra", "14 February 2025", "with general availability from 14 February 2025", ZA_URL),
    ]
    rows = engine.consolidate(plan)
    assert [(r["model"], r["release_date"], r["sources"]) for r in rows] == [
        ("Galaxy S25 Ultra", "2025-02-14", [ZA_URL])]
    assert engine.validation_report["dropped_filter_unknown"] == 2
    assert engine.validation_report["kept_filter_from_page_title"] == 1


def test_evidence_naming_the_country_proves_it():
    url = "https://www.techcentral.com/galaxy-a56"
    page = Page(url=url, title="Galaxy A56 review",
                text="Samsung says the Galaxy A56 is available in South Africa from 21 March 2025. " + "Review. " * 40)
    plan = _plan([FieldFilter(field="country", values=["South Africa"])])
    engine = ResearchEngine(search=FakeSearch(), fetcher=FakeFetcher(), extractor=Extractor(FakeLLM()), today=TODAY)
    engine.pages = {url: page}
    engine.raw_records = [_rec("Galaxy A56", "21 March 2025",
                               "The Galaxy A56 is available in South Africa from 21 March 2025", url)]
    rows = engine.consolidate(plan)
    assert [(r["model"], r["release_date"]) for r in rows] == [("Galaxy A56", "2025-03-21")]
    assert engine.validation_report["kept_filter_from_evidence"] == 1


def test_company_country_still_judged_after_merge():
    plan = ResearchPlan(intent="x", entity="company", fields=[FieldSpec(name="company"), FieldSpec(name="country")],
                        key_fields=["company"], filters=[FieldFilter(field="country", values=["Europe"])])
    assert not per_source(plan)


# ------------------------------------------------------------------ 3. '+' models stay apart

def test_plus_models_are_not_merged():
    recs = [_rec("Galaxy S23", "2023-02-17", "e", "a"), _rec("Galaxy S23+", "2023-02-17", "e", "a"),
            _rec("Galaxy S23 Plus", "2023-02-17", "e", "b"),
            _rec("Redmi Note 13 Pro", "2024-01-15", "e", "a", brand="Xiaomi"),
            _rec("Redmi Note 13 Pro+", "2024-01-15", "e", "a", brand="Xiaomi")]
    rows = merge_records(recs, _plan())
    assert sorted((r["model"], r["n_sources"]) for r in rows) == [
        ("Galaxy S23", 1), ("Galaxy S23+", 2), ("Redmi Note 13 Pro", 1), ("Redmi Note 13 Pro+", 1)]


def test_plus_model_not_grounded_by_base_model():
    url = "https://example.co.za/s23"
    page = Page(url=url, title="t", text="Galaxy S23 | 17 February 2023 | South Africa\n" + "x " * 100)
    rec = _rec("Galaxy S23+", "17 February 2023", "Galaxy S23 | 17 February 2023 | South Africa", url)
    kept, report = Validator(_plan(), today=TODAY).validate([rec], {url: page})
    assert kept == [] and report["dropped_missing_key"] == 1  # 'S23+' is not on the page


# ------------------------------------------------------------------ 4. dates without a year

def test_published_date_from_meta_jsonld_and_url():
    meta = '<html><head><meta property="article:published_time" content="2024-08-05T09:00:00+02:00"></head></html>'
    assert published_date(meta) == date(2024, 8, 5)
    jsonld = '<script type="application/ld+json">{"@type":"NewsArticle","datePublished":"2023-12-20"}</script>'
    assert published_date(jsonld) == date(2023, 12, 20)
    assert published_date("<html></html>", "https://www.itweb.co.za/2025/02/10/galaxy-s25/") == date(2025, 2, 10)
    assert published_date("<html></html>", "https://www.gsmarena.com/samsung_galaxy_s25-13610.php") is None


def test_year_from_publish_date():
    assert month_day("Starting August 13") == (8, 13)
    assert month_day("13th of Aug.") == (8, 13)
    assert month_day("August 13, 2024") is None
    assert year_from_published(8, 13, date(2024, 8, 5)).iso == "2024-08-13"
    assert year_from_published(1, 10, date(2024, 12, 20)).iso == "2025-01-10"  # next month, next year
    assert year_from_published(12, 12, date(2025, 2, 2)).iso == "2024-12-12"  # looking back a little


def test_validator_takes_year_from_publish_date():
    recs = [_rec("Galaxy A16", "Starting August 13", "Starting August 13 the Galaxy A16 is available at all Vodacom stores", ZA_URL),
            # the LLM added the year itself: accepted only when it is the publish-date year
            _rec("Galaxy A16", "2025-08-13", "Starting August 13 the Galaxy A16 is available", ZA_URL),
            _rec("Galaxy A16", "2023-08-13", "Starting August 13 the Galaxy A16 is available", ZA_URL)]
    kept, report = Validator(_plan(), today=TODAY).validate(recs, {ZA_URL: ZA_PAGE})
    assert [r["release_date"] for r in kept] == ["2025-08-13", "2025-08-13", None]
    assert report["values_year_from_publish_date"] == 1
    no_pub = ZA_PAGE.model_copy(update={"published": None})
    kept, report = Validator(_plan(), today=TODAY).validate(recs[:1], {ZA_URL: no_pub})
    assert kept[0]["release_date"] is None and report["values_removed_not_a_date"] == 1
