"""Local embedding generation package."""

from app.services.embedding.base import BaseEmbeddingProvider, validate_embedding_vectors
from app.services.embedding.embedding_factory import get_embedding_provider
from app.services.embedding.sentence_transformer_provider import (
    SentenceTransformerEmbeddingProvider,
)

__all__ = [
    "BaseEmbeddingProvider",
    "SentenceTransformerEmbeddingProvider",
    "get_embedding_provider",
    "validate_embedding_vectors",
]
