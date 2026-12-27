"""Abstract embedding provider interface and vector validation helpers."""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.core.exceptions import EmbeddingDimensionMismatchError, EmbeddingError


def validate_embedding_vectors(
    vectors: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimension: int,
    model_name: str,
) -> list[list[float]]:
    """Validate vector count, exact dimension, and finite numeric values."""
    if len(vectors) != expected_count:
        raise EmbeddingError(
            f"Embedding provider '{model_name}' returned {len(vectors)} vectors "
            f"for {expected_count} inputs."
        )

    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dimension:
            raise EmbeddingDimensionMismatchError(
                f"Embedding model '{model_name}' produced dimension {len(vec)}, "
                f"which does not match configured schema dimension {expected_dimension}."
            )
        floats: list[float] = []
        for value in vec:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise EmbeddingError(
                    f"Embedding vector at index {idx} from '{model_name}' contains "
                    "non-finite numeric values."
                )
            floats.append(numeric)
        validated.append(floats)

    return validated


class BaseEmbeddingProvider(ABC):
    """Interface for pluggable local embedding model providers."""

    model_name: str
    expected_dimension: int
    batch_size: int
    normalize_embeddings: bool

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate validated embeddings for a sequence of texts."""
