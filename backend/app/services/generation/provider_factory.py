"""Managed registry for reusable local LLM provider instances."""

import threading

from app.core.config import Settings
from app.services.generation.base import BaseLLMProvider
from app.services.generation.ollama_provider import OllamaProvider

_registry_lock = threading.Lock()
_provider_registry: dict[tuple[str, str, float], BaseLLMProvider] = {}


def get_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Return a cached local LLM provider matching the active settings."""
    key = (
        settings.ollama_base_url,
        settings.ollama_model,
        float(settings.ollama_timeout_seconds),
    )
    with _registry_lock:
        provider = _provider_registry.get(key)
        if provider is None:
            provider = OllamaProvider(
                base_url=settings.ollama_base_url,
                model_name=settings.ollama_model,
                timeout_seconds=settings.ollama_timeout_seconds,
            )
            _provider_registry[key] = provider
        return provider


def close_all_llm_providers() -> None:
    """Close and clear all managed LLM providers on application shutdown."""
    with _registry_lock:
        providers = list(_provider_registry.values())
        _provider_registry.clear()
    for provider in providers:
        try:
            provider.close()
        except Exception:
            pass
