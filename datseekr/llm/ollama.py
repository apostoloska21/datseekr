"""Ollama backend (local models such as qwen3:4b, llama3.1, mistral)."""

from __future__ import annotations

import os

import httpx

from .base import BaseLLM, LLMError


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(
        self,
        model: str = "qwen3:4b",
        *,
        host: str | None = None,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        think: bool | None = False,
        timeout: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(model, temperature)
        host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        if not host.startswith(("http://", "https://")):
            host = "http://" + host
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        # qwen3 and other reasoning models: think=False keeps replies short and JSON-only.
        self.think = think
        self.timeout = timeout
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout, transport=self._transport)
        return self._client

    async def acomplete(self, prompt: str, *, system: str | None = None, json_schema: dict | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
        }
        if json_schema is not None:
            payload["format"] = json_schema  # Ollama structured outputs
        if self.think is not None:
            payload["think"] = self.think

        client = self._get_client()
        url = f"{self.host}/api/chat"
        try:
            resp = await client.post(url, json=payload)
            if resp.status_code == 400 and "think" in resp.text.lower() and "think" in payload:
                payload.pop("think")  # older Ollama or a model without thinking support
                resp = await client.post(url, json=payload)
        except httpx.ConnectError as exc:
            raise LLMError(f"Cannot reach Ollama at {self.host}. Is `ollama serve` running?") from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama timed out after {self.timeout}s") from exc
        if resp.status_code == 404:
            raise LLMError(f"Model {self.model!r} not found in Ollama. Run: ollama pull {self.model}")
        if resp.status_code >= 400:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
        return resp.json().get("message", {}).get("content", "")

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
