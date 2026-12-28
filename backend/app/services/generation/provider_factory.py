"""Managed registry for reusable Google Gemini LLM provider instances."""

import hashlib
import threading

from app.core.config import Settings
from app.services.generation.base import BaseLLMProvider
from app.services.generation.gemini_provider import GeminiProvider

_registry_lock = threading.Lock()
_provider_registry: dict[tuple[str, float, str], BaseLLMProvider] = {}


def _fingerprint_secret(secret: str | None) -> str:
    """Hash API key so the raw secret is never stored in cache keys or logs."""
    if not secret:
        return "unset"
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]


def get_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Return a cached GeminiProvider matching the active settings."""
    api_key = settings.resolved_gemini_api_key
    key = (
        settings.gemini_model,
        float(settings.gemini_timeout_seconds),
        _fingerprint_secret(api_key),
    )
    with _registry_lock:
        provider = _provider_registry.get(key)
        if provider is None:
            provider = GeminiProvider(
                api_key=api_key,
                model_name=settings.gemini_model,
                timeout_seconds=settings.gemini_timeout_seconds,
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
