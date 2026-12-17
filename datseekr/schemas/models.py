"""Core data models shared by the Python SDK and (later) the Chrome extension."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["ai", "autonomous"]
FieldType = Literal["string", "date", "number", "url"]
SourceStatus = Literal["pending", "ok", "failed", "blocked", "skipped"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class FieldSpec(BaseModel):
    """One column the user wants in the output table."""

    name: str
    description: str = ""
    type: FieldType = "string"


class FieldFilter(BaseModel):
    """A condition from the request that every row must meet, e.g. "European" companies:
    field="country", values=["Europe"]. A region name in values stands for all its countries.
    Filters only remove rows, judged on the value that the scraped page states."""

    field: str
    values: list[str]


class ResearchPlan(BaseModel):
    """Output of the Query Analyzer: what to look for and how to judge it."""

    intent: str
    entity: str = Field(description="What a single output row represents, e.g. 'smartphone model'")
    fields: list[FieldSpec]
    key_fields: list[str] = Field(default_factory=list, description="Fields that identify a row (for dedup)")
    date_field: str | None = Field(default=None, description="Field the date range applies to")
    date_range: tuple[int, int] | None = None
    exclude_future: bool = Field(default=False, description="Drop rows whose date_field is in the future")
    coverage_field: str | None = Field(default=None, description="Field used to judge breadth, e.g. 'brand'")
    coverage_targets: list[str] = Field(default_factory=list, description="Values of coverage_field worth covering")
    preferred_domains: list[str] = Field(default_factory=list)
    filters: list[FieldFilter] = Field(default_factory=list, description="Conditions rows must meet")
    search_queries: list[str] = Field(default_factory=list)

    @property
    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]

    def field(self, name: str) -> FieldSpec | None:
        return next((f for f in self.fields if f.name == name), None)


class SearchResult(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""
    query: str = ""
    rank: int = 0


class Source(BaseModel):
    """A URL WebScout discovered, with what happened to it."""

    url: str
    title: str = ""
    snippet: str = ""
    query: str = ""
    score: float = 0.0
    iteration: int = 0
    status: SourceStatus = "pending"
    error: str | None = None
    records_found: int = 0
    records_kept: int = 0
    fetched_at: datetime | None = None


class Page(BaseModel):
    """A fetched web page reduced to readable text."""

    url: str
    title: str = ""
    text: str
    fetched_at: datetime = Field(default_factory=utcnow)
    published: date | None = Field(default=None, description="Publish date the page states (meta tags or URL)")


class Evaluation(BaseModel):
    sufficient: bool = False
    reasoning: str = ""
    missing: list[str] = Field(default_factory=list)
    new_queries: list[str] = Field(default_factory=list)


class IterationLog(BaseModel):
    iteration: int
    queries: list[str]
    new_sources: int = 0
    pages_ok: int = 0
    new_raw_records: int = 0
    total_rows: int = 0
    evaluation: Evaluation | None = None
