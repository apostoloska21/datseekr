"""HTML -> text, and text -> structured records (LLM reads ONLY the scraped page)."""

from __future__ import annotations

import asyncio
import logging
import re

from bs4 import BeautifulSoup

from ..llm.base import BaseLLM, LLMError
from ..schemas.models import Page, ResearchPlan

log = logging.getLogger("datseekr")


# --------------------------------------------------------------------------- HTML -> text

def _soup_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe"]):
        tag.decompose()
    # Keep tables readable: one row per line, cells separated by " | ".
    for table in soup.find_all("table"):
        lines = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if any(cells):
                lines.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(lines) + "\n")
    text = soup.get_text("\n")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def html_to_text(html: str, url: str = "") -> tuple[str, str]:
    """Return (title, main_text). Uses trafilatura for articles, keeps tables for list pages."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    has_tables = soup.find("table") is not None
    fallback = _soup_text(soup)
    try:
        import trafilatura

        main = trafilatura.extract(html, url=url or None, include_tables=True, include_comments=False,
                                   favor_recall=True, output_format="markdown") or ""
    except Exception:  # pragma: no cover - trafilatura is optional at runtime
        main = ""
    # Table-heavy pages (Wikipedia lists, spec databases) lose rows in article extraction.
    if not main or len(main) < 0.4 * len(fallback) or (has_tables and "|" not in main):
        return title, fallback
    return title, main


# --------------------------------------------------------------------------- chunking

def chunk_text(text: str, size: int = 6000, overlap: int = 300) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            end = cut if cut != -1 else end
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _relevance(chunk: str, plan: ResearchPlan) -> float:
    low = chunk.lower()
    score = 0.0
    if plan.date_range:
        for y in range(plan.date_range[0], plan.date_range[1] + 1):
            score += min(low.count(str(y)), 20)
    for t in plan.coverage_targets:
        score += 2 * min(low.count(t.lower()), 10)
    for w in re.findall(r"[a-z]{4,}", plan.entity.lower()):
        score += min(low.count(w), 10)
    return score


# --------------------------------------------------------------------------- LLM extraction

EXTRACT_SYSTEM = (
    "You are a precise data extraction engine. You copy facts that are explicitly written in the "
    "provided web page text. You NEVER use your own knowledge or memory. If a value is not written in "
    "the text, you return null for it. Wrong data is much worse than missing data."
)


def extraction_schema(plan: ResearchPlan) -> dict:
    props = {f.name: {"type": ["string", "null"]} for f in plan.fields}
    props["evidence"] = {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "records": {
                "type": "array",
                "items": {"type": "object", "properties": props, "required": [*plan.field_names, "evidence"]},
            }
        },
        "required": ["records"],
    }


def extraction_prompt(plan: ResearchPlan, page: Page, chunk: str) -> str:
    fields = "\n".join(f"- {f.name} ({f.type}): {f.description}" for f in plan.fields)
    constraints = []
    if plan.date_range and plan.date_field:
        constraints.append(f"Only {plan.entity} whose {plan.date_field} falls between "
                           f"{plan.date_range[0]} and {plan.date_range[1]}.")
    if plan.exclude_future:
        constraints.append("Skip items that are only announced, rumored, expected or 'coming soon'.")
    constraint_text = ("\nConstraints:\n" + "\n".join(f"- {c}" for c in constraints)) if constraints else ""
    return f"""Research goal: {plan.intent}

Extract one record per distinct {plan.entity} described in the PAGE TEXT below.
Fields:
{fields}
- evidence: the exact sentence or table row from the PAGE TEXT that contains these values (copy it verbatim)
{constraint_text}
Rules:
- Use ONLY the PAGE TEXT. Do not add items or values from memory.
- Copy dates exactly as written on the page (e.g. "2020, October 23" or "23 October 2020").
- Use null for any value that the page does not state.
- If the page has no matching items, return {{"records": []}}.

Return JSON: {{"records": [{{...}}]}}

PAGE URL: {page.url}
PAGE TITLE: {page.title}
PAGE TEXT:
\"\"\"
{chunk}
\"\"\""""


class Extractor:
    def __init__(self, llm: BaseLLM, *, chunk_chars: int = 6000, max_chunks_per_page: int = 4, concurrency: int = 2):
        self.llm = llm
        self.chunk_chars = chunk_chars
        self.max_chunks_per_page = max_chunks_per_page
        self._sem = asyncio.Semaphore(concurrency)

    def select_chunks(self, page: Page, plan: ResearchPlan) -> list[str]:
        chunks = chunk_text(page.text, self.chunk_chars)
        if len(chunks) <= self.max_chunks_per_page:
            return chunks
        ranked = sorted(range(len(chunks)), key=lambda i: _relevance(chunks[i], plan), reverse=True)
        keep = sorted(ranked[: self.max_chunks_per_page])
        return [chunks[i] for i in keep]

    async def aextract(self, page: Page, plan: ResearchPlan) -> list[dict]:
        schema = extraction_schema(plan)
        records: list[dict] = []
        for chunk in self.select_chunks(page, plan):
            async with self._sem:
                try:
                    data = await self.llm.ajson(extraction_prompt(plan, page, chunk), system=EXTRACT_SYSTEM,
                                                json_schema=schema)
                except LLMError as exc:
                    log.warning("extraction failed on %s: %s", page.url, exc)
                    continue
            rows = data.get("records", []) if isinstance(data, dict) else data if isinstance(data, list) else []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                clean = {f: _clean_value(row.get(f)) for f in plan.field_names}
                clean["evidence"] = _clean_value(row.get("evidence")) or ""
                clean["source_url"] = page.url
                clean["source_title"] = page.title
                records.append(clean)
        return records


_NULLS = {"", "null", "none", "n/a", "na", "unknown", "not specified", "not stated", "-", "—"}


def _clean_value(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        value = str(value)
    if not isinstance(value, str):
        return None
    value = value.strip()
    return None if value.lower() in _NULLS else value
