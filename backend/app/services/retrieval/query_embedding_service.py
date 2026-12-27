"""Query embedding service reusing the managed Sentence Transformers provider."""

import logging
import math

from app.core.config import Settings
from app.core.exceptions import (
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    RequestValidationException,
)
from app.services.embedding.base import BaseEmbeddingProvider, validate_embedding_vectors
from app.services.embedding.embedding_factory import get_embedding_provider

logger = logging.getLogger(__name__)


class QueryEmbeddingService:
    """Validate natural-language queries and embed them with the indexed model."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedding_provider: BaseEmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider or get_embedding_provider(settings)

    def normalize_query(self, raw_query: str) -> str:
        """Trim and validate query text against empty and max-length constraints."""
        if not isinstance(raw_query, str):
            raise RequestValidationException("Search query must be a string.")
        cleaned = raw_query.strip()
        if not cleaned:
            raise RequestValidationException("Search query cannot be empty.")
        if len(cleaned) > self.settings.retrieval_max_query_length:
            raise RequestValidationException(
                f"Search query exceeds the maximum length of "
                f"{self.settings.retrieval_max_query_length} characters."
            )
        return cleaned

    def embed_query(self, raw_query: str) -> tuple[str, list[float]]:
        """Return (normalized_query, validated_384d_vector) using the shared provider."""
        cleaned_query = self.normalize_query(raw_query)

        try:
            vectors = self.embedding_provider.embed_texts([cleaned_query])
        except EmbeddingError:
            raise
        except Exception as exc:
            logger.error(
                "Query embedding failed for model '%s' (query_len=%d).",
                self.embedding_provider.model_name,
                len(cleaned_query),
            )
            raise EmbeddingError("Failed to generate embedding for search query.") from exc

        validated = validate_embedding_vectors(
            vectors,
            expected_count=1,
            expected_dimension=self.settings.embedding_dimension,
            model_name=self.embedding_provider.model_name,
        )
        vector = validated[0]

        if len(vector) != self.settings.embedding_dimension:
            raise EmbeddingDimensionMismatchError(
                f"Query embedding dimension {len(vector)} does not match configured "
                f"dimension {self.settings.embedding_dimension}."
            )

        norm = math.sqrt(sum(v * v for v in vector))
        if not math.isfinite(norm) or norm == 0.0:
            raise EmbeddingError("Query embedding vector has zero or non-finite norm.")

        if self.embedding_provider.normalize_embeddings and abs(norm - 1.0) > 1e-3:
            vector = [v / norm for v in vector]

        return cleaned_query, vector
