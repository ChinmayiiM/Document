"""Semantic search and pgvector retrieval package."""

from app.services.retrieval.query_embedding_service import QueryEmbeddingService
from app.services.retrieval.retrieval_service import (
    NeighborChunk,
    RetrievalResult,
    RetrievalService,
    RetrievedChunk,
)
from app.services.retrieval.scoring import (
    cosine_distance_to_similarity,
    similarity_to_max_cosine_distance,
)

__all__ = [
    "NeighborChunk",
    "QueryEmbeddingService",
    "RetrievalResult",
    "RetrievalService",
    "RetrievedChunk",
    "cosine_distance_to_similarity",
    "similarity_to_max_cosine_distance",
]
