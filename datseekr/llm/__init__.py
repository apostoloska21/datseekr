from __future__ import annotations

from .base import BaseLLM, LLMError, parse_json
from .ollama import OllamaLLM
from .openai_compat import OpenAICompatibleLLM

__all__ = ["BaseLLM", "LLMError", "OllamaLLM", "OpenAICompatibleLLM", "get_llm", "parse_json"]


def get_llm(llm: str | BaseLLM = "ollama", model: str | None = None, **options) -> BaseLLM:
    """Resolve `llm="ollama"` style names (or pass a BaseLLM instance through)."""
    if isinstance(llm, BaseLLM):
        return llm
    name = llm.lower()
    if name == "ollama":
        return OllamaLLM(model or "qwen3:4b", **options)
    if name in {"openai", "openai-compatible", "lmstudio", "vllm", "llamacpp"}:
        if not model:
            raise ValueError("model is required for OpenAI-compatible backends")
        return OpenAICompatibleLLM(model, **options)
    raise ValueError(f"Unknown llm backend {llm!r}. Use 'ollama', 'openai', or pass a BaseLLM instance.")
