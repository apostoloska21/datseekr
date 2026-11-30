"""Pluggable LLM interface. The LLM plans, extracts and evaluates; it never supplies facts."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any


class LLMError(RuntimeError):
    pass


class LLMTimeout(LLMError):
    """The model took too long; callers may retry with a smaller input."""


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_json(text: str) -> Any:
    """Parse JSON from an LLM reply, tolerating <think> blocks, code fences and chatter."""
    if text is None:
        raise ValueError("empty LLM reply")
    cleaned = _THINK_RE.sub("", text).strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = cleaned.find(open_ch), cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"could not parse JSON from LLM reply: {text[:200]!r}")


class BaseLLM(ABC):
    """Subclass this to add a new backend (OpenAI-compatible, llama.cpp, Anthropic, ...)."""

    name: str = "base"

    def __init__(self, model: str, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature

    @abstractmethod
    async def acomplete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict | None = None,
    ) -> str:
        """Return the raw text reply."""

    async def ajson(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict | None = None,
        retries: int = 1,
    ) -> Any:
        """Ask for JSON and parse it, retrying once with a stricter reminder."""
        last: Exception | None = None
        for attempt in range(retries + 1):
            p = prompt if attempt == 0 else prompt + "\n\nReturn ONLY valid JSON. No prose, no code fences."
            raw = await self.acomplete(p, system=system, json_schema=json_schema)
            try:
                return parse_json(raw)
            except ValueError as exc:
                last = exc
        raise LLMError(str(last))

    async def acheck(self) -> None:
        """Fail fast before a run if the backend is unreachable or the model is missing."""
        return None

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"
