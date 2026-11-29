"""Recipes: optional presets for common kinds of research.

A recipe fixes the columns, the row identity, date rules and good sources for one kind of question.
The core never depends on a recipe: without one, the planner designs the table from the query.

    WebScout.scrape("Smartphones released 2020-2026", recipe="products-release-dates")

Add your own with `register_recipe(Recipe(...))`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel

from .schemas.models import FieldSpec, ResearchPlan


@dataclass
class Recipe:
    name: str
    description: str
    fields: list[FieldSpec]
    key_fields: list[str]
    date_field: str | None = None
    exclude_future: bool | None = None  # None = let the planner decide from the query
    coverage_field: str | None = None
    preferred_domains: list[str] = field(default_factory=list)

    @property
    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]


_RECIPES: dict[str, Recipe] = {}


def register_recipe(recipe: Recipe) -> Recipe:
    _RECIPES[recipe.name] = recipe
    return recipe


def get_recipe(recipe: str | Recipe) -> Recipe:
    if isinstance(recipe, Recipe):
        return recipe
    try:
        return _RECIPES[recipe]
    except KeyError:
        raise ValueError(f"Unknown recipe {recipe!r}. Available: {', '.join(sorted(_RECIPES))}") from None


def list_recipes() -> dict[str, str]:
    return {name: r.description for name, r in sorted(_RECIPES.items())}


def fields_from_schema(schema: type[BaseModel]) -> list[FieldSpec]:
    """Turn a pydantic model into output columns (dates and numbers are detected from type hints)."""
    specs = []
    for name, info in schema.model_fields.items():
        hint = str(info.annotation).lower()
        if "date" in hint or "date" in name:
            ftype = "date"
        elif any(t in hint for t in ("int", "float", "decimal")):
            ftype = "number"
        elif "url" in hint or "url" in name:
            ftype = "url"
        else:
            ftype = "string"
        specs.append(FieldSpec(name=name, description=info.description or "", type=ftype))
    return specs


def apply_overrides(plan: ResearchPlan, fields: list[FieldSpec] | None, recipe: Recipe | None) -> ResearchPlan:
    """User-given columns and recipe rules always win over what the planner guessed."""
    update: dict = {}
    if recipe is not None:
        fields = fields or recipe.fields
        update["key_fields"] = recipe.key_fields
        if recipe.date_field:
            update["date_field"] = recipe.date_field
        if recipe.exclude_future is not None:
            update["exclude_future"] = recipe.exclude_future
        if recipe.coverage_field:
            update["coverage_field"] = recipe.coverage_field
        update["preferred_domains"] = list(dict.fromkeys(recipe.preferred_domains + plan.preferred_domains))
    if fields:
        planned = {f.name: f for f in plan.fields}
        merged = []
        for f in fields:
            p = planned.get(f.name)
            merged.append(FieldSpec(name=f.name, description=f.description or (p.description if p else ""),
                                    type=f.type if f.type != "string" or p is None else p.type))
        update["fields"] = merged
        names = [f.name for f in merged]
        keys = [k for k in update.get("key_fields", plan.key_fields) if k in names]
        update["key_fields"] = keys or names[:1]
        date_field = update.get("date_field", plan.date_field)
        if date_field not in names:
            update["date_field"] = next((f.name for f in merged if f.type == "date"), None)
        if update.get("coverage_field", plan.coverage_field) not in names:
            update["coverage_field"] = None
    return plan.model_copy(update=update)


register_recipe(Recipe(
    name="products-release-dates",
    description="Products (phones, laptops, consoles...) with announcement and commercial release dates; "
                "drops announced-only, expected or future items.",
    fields=[
        FieldSpec(name="brand", description="manufacturer"),
        FieldSpec(name="model", description="product/model name without the brand"),
        FieldSpec(name="announcement_date", description="date first officially announced", type="date"),
        FieldSpec(name="release_date", description="date it first went on sale", type="date"),
        FieldSpec(name="release_country", description="country or region of first sale"),
    ],
    key_fields=["brand", "model"],
    date_field="release_date",
    exclude_future=True,
    coverage_field="brand",
    preferred_domains=["gsmarena.com", "wikipedia.org", "phonearena.com"],
))

register_recipe(Recipe(
    name="papers",
    description="Scientific papers with authors, year, venue and link.",
    fields=[
        FieldSpec(name="title", description="paper title"),
        FieldSpec(name="authors", description="author names as listed"),
        FieldSpec(name="year", description="publication year", type="date"),
        FieldSpec(name="venue", description="journal, conference or arXiv"),
        FieldSpec(name="url", description="link to the paper (DOI, arXiv or publisher)", type="url"),
    ],
    key_fields=["title"],
    date_field="year",
    coverage_field="venue",
    preferred_domains=["arxiv.org", "semanticscholar.org", "paperswithcode.com", "aclanthology.org"],
))

register_recipe(Recipe(
    name="companies",
    description="Companies or organisations with country, focus and website.",
    fields=[
        FieldSpec(name="company", description="company name"),
        FieldSpec(name="country", description="headquarters country"),
        FieldSpec(name="focus", description="what they build or do, in a few words"),
        FieldSpec(name="founded", description="year founded", type="date"),
        FieldSpec(name="website", description="official website", type="url"),
    ],
    key_fields=["company"],
    coverage_field="country",
    preferred_domains=["wikipedia.org", "crunchbase.com"],
))
