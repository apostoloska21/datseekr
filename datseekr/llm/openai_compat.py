"""Any OpenAI-compatible chat endpoint: LM Studio, vLLM, llama.cpp server, OpenRouter, OpenAI."""

from __future__ import annotations

import os

import httpx

from .base import BaseLLM, LLMError, LLMTimeout


class OpenAICompatibleLLM(BaseLLM):
    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(model, temperature)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:1234/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or "not-needed"
        self.timeout = timeout
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def acomplete(self, prompt: str, *, system: str | None = None, json_schema: dict | None = None) -> str:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout, transport=self._transport)
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        try:
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "temperature": self.temperature},
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"LLM timed out after {self.timeout}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Cannot reach {self.base_url}: {exc}") from exc
        if resp.status_code >= 400:
            raise LLMError(f"LLM error {resp.status_code}: {resp.text[:300]}")
        return resp.json()["choices"][0]["message"]["content"] or ""

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
