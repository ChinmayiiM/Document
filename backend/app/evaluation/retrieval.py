"""Isolated retrieval backend for offline chunking-strategy evaluation."""

import math
import uuid
from dataclasses import dataclass
from typing import Protocol

from app.evaluation.metrics import EvaluatedChunkRef
from app.services.chunking.base import GeneratedChunk
from app.services.retrieval.scoring import cosine_distance_to_similarity


@dataclass(slots=True)
class EvaluationSearchHit:
    """Single ranked hit returned by an isolated evaluation index."""

    chunk: EvaluatedChunkRef
    similarity: float


class EvaluationIndex(Protocol):
    """Protocol implemented by isolated evaluation vector indexes."""

    def search(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        min_similarity: float,
    ) -> list[EvaluationSearchHit]:
        """Return deterministically ordered top-K hits at or above `min_similarity`."""


def _cosine_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine distance in [0.0, 2.0] matching pgvector `<=>` semantics."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    cosine_sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(0.0, min(2.0, 1.0 - cosine_sim))


class InMemoryVectorIndex:
    """Strategy-isolated in-memory cosine similarity index.

    Uses the exact same `cosine_distance_to_similarity` conversion, `min_similarity`
    cutoff, `top_k` limit, and deterministic tie-breaking order
    `(similarity desc, chunk_index asc, chunk_id asc)` as PostgreSQL `RetrievalService`,
    while guaranteeing zero writes to production PostgreSQL tables.
    """

    def __init__(
        self,
        *,
        chunks: list[GeneratedChunk],
        vectors: list[list[float]],
        logical_id_by_doc_uuid: dict[str, str],
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")

        self._entries: list[tuple[EvaluatedChunkRef, list[float]]] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            logical_doc_id = logical_id_by_doc_uuid.get(
                str(chunk.document_id),
                str(chunk.document_id),
            )
            chunk_id = str(
                uuid.uuid5(
                    chunk.document_id,
                    f"{chunk.strategy_name}:{chunk.chunk_index}",
                )
            )
            self._entries.append(
                (
                    EvaluatedChunkRef(
                        chunk_id=chunk_id,
                        doc_id=logical_doc_id,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        source_page_number=chunk.source_page_number,
                        source_locator=chunk.source_locator,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                    ),
                    vector,
                )
            )

    def search(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        min_similarity: float,
    ) -> list[EvaluationSearchHit]:
        """Rank indexed chunks using cosine similarity with deterministic tie-breaking."""
        hits: list[EvaluationSearchHit] = []
        for ref, vec in self._entries:
            dist = _cosine_distance(query_vector, vec)
            sim = cosine_distance_to_similarity(dist)
            if sim >= min_similarity:
                hits.append(EvaluationSearchHit(chunk=ref, similarity=sim))

        hits.sort(
            key=lambda h: (
                -round(h.similarity, 10),
                h.chunk.chunk_index,
                h.chunk.chunk_id,
            )
        )
        return hits[:top_k]
