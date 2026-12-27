"""Factory returning a managed, reusable embedding provider from settings."""

import threading

from app.core.config import Settings
from app.services.embedding.base import BaseEmbeddingProvider
from app.services.embedding.sentence_transformer_provider import (
    SentenceTransformerEmbeddingProvider,
)

_PROVIDER_REGISTRY: dict[tuple[str, int, int, bool, str], BaseEmbeddingProvider] = {}
_PROVIDER_LOCK = threading.Lock()


def get_embedding_provider(settings: Settings) -> BaseEmbeddingProvider:
    """Return a reusable SentenceTransformerEmbeddingProvider for the given settings."""
    key = (
        settings.embedding_model,
        settings.embedding_dimension,
        settings.embedding_batch_size,
        settings.embedding_normalize,
        settings.embedding_device,
    )
    with _PROVIDER_LOCK:
        provider = _PROVIDER_REGISTRY.get(key)
        if provider is None:
            provider = SentenceTransformerEmbeddingProvider(
                model_name=settings.embedding_model,
                expected_dimension=settings.embedding_dimension,
                batch_size=settings.embedding_batch_size,
                normalize_embeddings=settings.embedding_normalize,
                device=settings.embedding_device,
            )
            _PROVIDER_REGISTRY[key] = provider
        return provider
