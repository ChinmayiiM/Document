"""Optional smoke test verifying real SentenceTransformer model loading and 384-d output.

Skipped by default in offline/fast test runs. Enable by setting:
    RUN_REAL_EMBEDDING_TESTS=1 pytest tests/integration/test_real_embedding_smoke.py
"""

import math
import os

import pytest

from app.core.config import Settings
from app.services.embedding.sentence_transformer_provider import (
    SentenceTransformerEmbeddingProvider,
)


@pytest.mark.skipif(
    os.environ.get("RUN_REAL_EMBEDDING_TESTS") != "1",
    reason="Set RUN_REAL_EMBEDDING_TESTS=1 to run the real SentenceTransformer model smoke test.",
)
def test_real_sentence_transformer_model_generates_384d_normalized_vectors() -> None:
    """Loads the configured real SentenceTransformer model and verifies 384-d normalized output."""
    settings = Settings(_env_file=None)
    provider = SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model,
        expected_dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        normalize_embeddings=settings.embedding_normalize,
        device=settings.embedding_device,
    )

    vectors = provider.embed_texts(
        [
            "Document Q&A with verifiable citations.",
            "PostgreSQL pgvector stores 384-dimensional embeddings.",
        ]
    )

    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == settings.embedding_dimension == 384
        assert all(math.isfinite(v) for v in vec)
        norm = math.sqrt(sum(v * v for v in vec))
        assert abs(norm - 1.0) < 1e-4
