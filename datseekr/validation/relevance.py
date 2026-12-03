"""Topic check: drop rows that are grounded on the page but are not the kind of thing asked for.

Example: a "tech launches 2026" news page mentions GTA VI and GPT-6.2 next to phones. Their evidence
really is on the page, so grounding keeps them, but they are not smartphones.

This filter can only REMOVE rows. It never adds or changes values, so the rule "every value comes
from a scraped page" still holds. If the LLM fails, all rows are kept.
"""

from __future__ import annotations

import logging

from ..llm.base import BaseLLM, LLMError
from ..schemas.models import ResearchPlan

log = logging.getLogger("datseekr")

RELEVANCE_SYSTEM = (
    "You are a strict relevance classifier. For each numbered item you decide only whether it is the "
    "requested kind of thing. You do not add, correct or complete any data."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"index": {"type": "integer"}, "match": {"type": "boolean"}},
                "required": ["index", "match"],
            },
        }
    },
    "required": ["items"],
}


def item_name(record: dict, plan: ResearchPlan) -> str:
    """Only the identifying fields ("Apple iPhone 12 Pro"). The evidence line is left out: the name is
    enough to tell a phone from a video game, and long spec-table lines only confuse small models."""
    keys = plan.key_fields or plan.field_names[:1]
    return " ".join(str(record.get(k)) for k in keys if record.get(k))


def relevance_prompt(records: list[dict], plan: ResearchPlan) -> str:
    lines = "\n".join(f"{i}. {item_name(r, plan)}" for i, r in enumerate(records))
    return f"""Research goal: {plan.intent}
Each row of the result must be one: {plan.entity}

For every item below answer match=false ONLY if it is clearly something else (for example a video
game, an AI model, a chip, a film or a news headline when the goal asks for {plan.entity}).
Variants, editions, versions and sizes of a {plan.entity} are still a {plan.entity}: match=true.
If you are not sure, answer match=true. Answer for every index.

Items:
{lines}

Return JSON: {{"items": [{{"index": 0, "match": true}}, ...]}}"""


class RelevanceFilter:
    def __init__(self, llm: BaseLLM, *, batch_size: int = 40):
        self.llm = llm
        self.batch_size = batch_size

    async def afilter(self, records: list[dict], plan: ResearchPlan) -> tuple[list[dict], list[dict]]:
        """Return (kept, dropped)."""
        if not records:
            return [], []
        kept: list[dict] = []
        dropped: list[dict] = []
        for start in range(0, len(records), self.batch_size):
            batch = records[start : start + self.batch_size]
            try:
                data = await self.llm.ajson(relevance_prompt(batch, plan), system=RELEVANCE_SYSTEM,
                                            json_schema=_SCHEMA)
            except LLMError as exc:
                log.warning("relevance check failed, keeping %d rows: %s", len(batch), exc)
                kept.extend(batch)
                continue
            items = data.get("items", []) if isinstance(data, dict) else data if isinstance(data, list) else []
            off_topic = {int(it["index"]) for it in items
                         if isinstance(it, dict) and it.get("match") is False and str(it.get("index", "")).isdigit()}
            for i, rec in enumerate(batch):
                (dropped if i in off_topic else kept).append(rec)
        if dropped:
            log.info("relevance: dropped %d off-topic rows", len(dropped))
        return kept, dropped
