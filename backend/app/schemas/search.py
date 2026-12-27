"""Pydantic request and response schemas for semantic search and retrieval."""

import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.retrieval.retrieval_service import (
    NeighborChunk,
    RetrievalResult,
    RetrievedChunk,
)


class SearchRequest(BaseModel):
    """Natural-language semantic search request."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        description="Natural-language search query.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Maximum number of ranked chunks to return (bounded by RETRIEVAL_MAX_TOP_K).",
    )
    min_similarity: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum cosine similarity threshold in [0.0, 1.0].",
    )
    document_ids: list[uuid.UUID] = Field(
        default_factory=list,
        description="Optional list of document UUIDs to restrict search scope.",
    )
    include_neighbors: bool = Field(
        default=False,
        description="Whether to include controlled adjacent chunk context for each match.",
    )

    @field_validator("query")
    @classmethod
    def _strip_and_validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty or whitespace only.")
        return cleaned


class NeighborChunkItem(BaseModel):
    """Adjacent chunk context returned when include_neighbors=true."""

    chunk_id: uuid.UUID
    chunk_index: int
    text: str
    source_page_number: int | None = None
    source_locator: str | None = None

    @classmethod
    def from_neighbor(cls, neighbor: NeighborChunk) -> "NeighborChunkItem":
        """Build schema from NeighborChunk dataclass."""
        return cls(
            chunk_id=neighbor.chunk_id,
            chunk_index=neighbor.chunk_index,
            text=neighbor.text,
            source_page_number=neighbor.source_page_number,
            source_locator=neighbor.source_locator,
        )


class SearchResultItem(BaseModel):
    """Single ranked passage returned by semantic similarity search."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    text: str
    similarity: float = Field(
        ...,
        description="Cosine similarity score in [-1.0, 1.0] derived as 1 - cosine_distance.",
    )
    token_count: int
    source_page_number: int | None = Field(
        default=None,
        description="Original 1-based PDF page number when applicable; null for DOCX/TXT.",
    )
    source_locator: str | None = Field(
        default=None,
        description=(
            "Stable source locator (e.g. 'page:4', 'section:1:paragraphs:0-2', 'lines:1-50')."
        ),
    )
    section_title: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    neighbors: list[NeighborChunkItem] = Field(default_factory=list)

    @classmethod
    def from_retrieved_chunk(cls, chunk: RetrievedChunk) -> "SearchResultItem":
        """Build schema from RetrievedChunk dataclass."""
        return cls(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            similarity=chunk.similarity,
            token_count=chunk.token_count,
            source_page_number=chunk.source_page_number,
            source_locator=chunk.source_locator,
            section_title=chunk.section_title,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            metadata=dict(chunk.metadata),
            neighbors=[NeighborChunkItem.from_neighbor(n) for n in chunk.neighbors],
        )


class SearchResponse(BaseModel):
    """Ranked semantic search response with source-location metadata."""

    query: str
    results: list[SearchResultItem]
    total_results: int
    top_k: int
    min_similarity: float
    embedding_model: str

    @classmethod
    def from_retrieval_result(cls, result: RetrievalResult) -> "SearchResponse":
        """Build SearchResponse from RetrievalResult."""
        return cls(
            query=result.query,
            results=[SearchResultItem.from_retrieved_chunk(c) for c in result.results],
            total_results=result.total_results,
            top_k=result.top_k,
            min_similarity=result.min_similarity,
            embedding_model=result.embedding_model,
        )
