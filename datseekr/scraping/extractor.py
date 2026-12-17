"""HTML -> text, and text -> structured records (LLM reads ONLY the scraped page)."""

from __future__ import annotations

import asyncio
import logging
import re
import time

from bs4 import BeautifulSoup

from ..llm.base import BaseLLM, LLMError, LLMTimeout
from ..schemas.models import Page, ResearchPlan
from ..validation.date_context import is_release_field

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


# Separate neighbouring elements: '<span>By TwistedMexi</span><span>Better Exceptions</span>' became
# 'By TwistedMexiBetter Exceptions' (and 'Oxford IonicsUnicorn'), which gave mods the wrong author.
_ELEMENT_END = re.compile(r"(?<=[^\s>])(</(?:span|a|div|p|li|h[1-6]|strong|b|em|i|small|label|button|dt|dd|"
                          r"figcaption|time|cite)>)", re.I)


def _separate_elements(html: str) -> str:
    return _ELEMENT_END.sub(r" \1", html)


def html_to_text(html: str, url: str = "") -> tuple[str, str]:
    """Return (title, main_text). Uses trafilatura for articles, keeps tables for list pages."""
    html = _separate_elements(html)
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

def _is_row(line: str) -> bool:
    return line.count("|") >= 2


def _table_header(text: str, start: int) -> str:
    """If `start` falls inside a table ('a | b | c' lines), return that table's header line(s), so a
    chunk that begins mid-table still says which column is which ('Mod | Creator | Latest version')."""
    line_start = text.rfind("\n", 0, start) + 1
    first = text[line_start:text.find("\n", line_start) if "\n" in text[line_start:] else len(text)]
    if not _is_row(first) and not _is_row(text[start:text.find("\n", start) if "\n" in text[start:] else len(text)]):
        return ""
    lines = text[:line_start].split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    i = len(lines)
    while i > 0 and _is_row(lines[i - 1]):
        i -= 1
    if i == len(lines):
        return ""
    header = [lines[i]]
    if i + 1 < len(lines) and re.fullmatch(r"[\s|:\-]+", lines[i + 1]):  # markdown '|---|---|'
        header.append(lines[i + 1])
    return "\n".join(header) + "\n"


def chunk_text(text: str, size: int = 3500, overlap: int = 300) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        header = ""
        if start > 0:  # begin on a whole line, and repeat the table header if we are inside a table
            nl = text.find("\n", start, start + size // 4)
            if nl != -1 and text[start - 1] != "\n":
                start = nl + 1
            header = _table_header(text, start)
            if len(header) > size // 4 or text.startswith(header, start):
                header = ""
        room = size - len(header)
        end = min(len(text), start + room)
        if end < len(text):
            cut = text.rfind("\n", start + room // 2, end)
            end = cut if cut != -1 else end
        chunks.append(header + text[start:end])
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
    if plan.date_field and is_release_field(plan.date_field):
        constraints.append(f"{plan.date_field} is the day the item went on sale. A pre-order date, a "
                           "promotion or discount date, or a software update date is not it: use null.")
    constraint_text = ("\nConstraints:\n" + "\n".join(f"- {c}" for c in constraints)) if constraints else ""
    return f"""Research goal: {plan.intent}

Extract one record per distinct {plan.entity} described in the PAGE TEXT below.
Fields:
{fields}
- evidence: the exact sentence or table row from the PAGE TEXT that contains these values (copy it verbatim)
{constraint_text}
Rules:
- Use ONLY the PAGE TEXT. Do not add items or values from memory.
- Copy dates exactly as written on the page (e.g. "2020, October 23" or "23 October 2020"). If the
  page writes no year ("Starting August 13"), copy it without a year; never add one.
- Copy names in full as written. Never cut a name in the wrong place: "Nothing Phone (3a)" is
  brand "Nothing" + model "Phone (3a)", not brand "Phone".
- A maker/company field holds the company (e.g. "Apple", "Samsung"), never a product line
  ("iPhone", "Galaxy S"). Use the company name only if the page text states it.
- One record per item. If a line lists several items or variants together
  ("X8 Series (Standard, Pro, Pro Max)"), write one record for each of them.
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
    """Reads page text with the LLM. Long pages are split into small chunks (short LLM answers are
    fast and rarely time out); a chunk that still times out is split in half and retried once.

    concurrency=1 by default: a local Ollama on one laptop GPU gets slower, not faster, with parallel
    requests (measured on the first real runs, 2026-11-30). Raise it for a server with several GPUs."""

    def __init__(self, llm: BaseLLM, *, chunk_chars: int = 3500, max_chunks_per_page: int = 8,
                 concurrency: int = 1, min_split_chars: int = 800):
        self.llm = llm
        self.chunk_chars = chunk_chars
        self.max_chunks_per_page = max_chunks_per_page
        self.min_split_chars = min_split_chars
        self._sem = asyncio.Semaphore(concurrency)
        self.timeouts = 0
        self.deadline: float | None = None  # time.time(); set by the engine for time_limit
        self.skipped_chunks = 0

    def select_chunks(self, page: Page, plan: ResearchPlan) -> list[str]:
        chunks = chunk_text(page.text, self.chunk_chars)
        if len(chunks) <= self.max_chunks_per_page:
            return chunks
        ranked = sorted(range(len(chunks)), key=lambda i: _relevance(chunks[i], plan), reverse=True)
        keep = sorted(ranked[: self.max_chunks_per_page])
        return [chunks[i] for i in keep]

    async def _extract_chunk(self, page: Page, plan: ResearchPlan, chunk: str, schema: dict,
                             split_ok: bool = True) -> list[dict]:
        try:
            async with self._sem:
                # Pages are queued all at once, so the time limit must be checked when a chunk's turn
                # comes, not when the page was queued.
                if self.deadline is not None and time.time() >= self.deadline:
                    self.skipped_chunks += 1
                    return []
                data = await self.llm.ajson(extraction_prompt(plan, page, chunk), system=EXTRACT_SYSTEM,
                                            json_schema=schema)
        except LLMTimeout as exc:
            self.timeouts += 1
            if split_ok and len(chunk) >= 2 * self.min_split_chars:
                log.info("timeout on %s; retrying the chunk in two halves", page.url)
                halves = chunk_text(chunk, len(chunk) // 2 + 1, overlap=150)
                parts = await asyncio.gather(*(self._extract_chunk(page, plan, h, schema, split_ok=False)
                                               for h in halves))
                return [r for part in parts for r in part]
            log.warning("extraction failed on %s: %s", page.url, exc)
            return []
        except LLMError as exc:
            log.warning("extraction failed on %s: %s", page.url, exc)
            return []
        rows = data.get("records", []) if isinstance(data, dict) else data if isinstance(data, list) else []
        return [r for r in rows if isinstance(r, dict)]

    async def aextract(self, page: Page, plan: ResearchPlan) -> list[dict]:
        schema = extraction_schema(plan)
        parts = await asyncio.gather(*(self._extract_chunk(page, plan, c, schema)
                                       for c in self.select_chunks(page, plan)))
        records: list[dict] = []
        for row in (r for part in parts for r in part):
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
    # Markdown leftovers: 'vidaecaffe.\n**\n**' (companydata.com cards).
    value = re.sub(r"\s+", " ", re.sub(r"\*\*|__", " ", value)).strip(" *_|")
    return None if not value or value.lower() in _NULLS else value
