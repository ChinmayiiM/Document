"""Pydantic request and response schemas for grounded answer generation."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.generation.answer_service import (
    AnswerResult,
    ProviderSummary,
    RetrievalSummary,
)
from app.services.generation.citation_validator import (
    RejectedCitation,
    ValidatedCitation,
)


class AnswerRequest(BaseModel):
    """Grounded document Q&A request."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=1,
        description="Natural-language question grounded in uploaded documents.",
    )
    document_ids: list[uuid.UUID] = Field(
        default_factory=list,
        description="Optional list of document UUIDs to restrict evidence retrieval.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Maximum number of retrieved chunks (bounded by RETRIEVAL_MAX_TOP_K).",
    )
    min_similarity: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum cosine similarity threshold in [0.0, 1.0].",
    )

    @field_validator("question")
    @classmethod
    def _strip_and_validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace only.")
        return cleaned


class VerifiedCitationItem(BaseModel):
    """Citation verified against exact retrieved PostgreSQL chunk metadata."""

    source_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    source_page_number: int | None = Field(
        default=None,
        description="1-based PDF page number when applicable; null for DOCX/TXT.",
    )
    source_locator: str | None = Field(
        default=None,
        description="Exact stored source locator (e.g. 'page:4', 'section:1:paragraphs:0-2').",
    )
    section_title: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    similarity: float
    excerpt: str | None = None

    @classmethod
    def from_validated(cls, item: ValidatedCitation) -> "VerifiedCitationItem":
        """Build schema from ValidatedCitation dataclass."""
        return cls(
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            filename=item.filename,
            chunk_index=item.chunk_index,
            source_page_number=item.source_page_number,
            source_locator=item.source_locator,
            section_title=item.section_title,
            char_start=item.char_start,
            char_end=item.char_end,
            similarity=item.similarity,
            excerpt=item.excerpt,
        )


class RejectedCitationItem(BaseModel):
    """Model citation rejected by application-side verification."""

    reason: str
    raw_source_id: str | None = None
    raw_document_id: str | None = None
    raw_chunk_id: str | None = None
    raw_source_page_number: Any = None
    raw_source_locator: str | None = None

    @classmethod
    def from_rejected(cls, item: RejectedCitation) -> "RejectedCitationItem":
        """Build schema from RejectedCitation dataclass."""
        return cls(
            reason=item.reason,
            raw_source_id=item.raw_source_id,
            raw_document_id=item.raw_document_id,
            raw_chunk_id=item.raw_chunk_id,
            raw_source_page_number=item.raw_source_page_number,
            raw_source_locator=item.raw_source_locator,
        )


class RetrievalMetadataItem(BaseModel):
    """Retrieval and context-assembly summary attached to an answer response."""

    top_k: int
    min_similarity: float
    retrieved_chunks_count: int
    context_chunks_count: int
    context_chars: int
    truncated_chunks_count: int
    embedding_model: str

    @classmethod
    def from_summary(cls, summary: RetrievalSummary) -> "RetrievalMetadataItem":
        """Build schema from RetrievalSummary dataclass."""
        return cls(
            top_k=summary.top_k,
            min_similarity=summary.min_similarity,
            retrieved_chunks_count=summary.retrieved_chunks_count,
            context_chunks_count=summary.context_chunks_count,
            context_chars=summary.context_chars,
            truncated_chunks_count=summary.truncated_chunks_count,
            embedding_model=summary.embedding_model,
        )


class ProviderMetadataItem(BaseModel):
    """Sanitized local LLM provider metadata."""

    provider: str
    model: str
    llm_called: bool
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None

    @classmethod
    def from_summary(cls, summary: ProviderSummary) -> "ProviderMetadataItem":
        """Build schema from ProviderSummary dataclass."""
        return cls(
            provider=summary.provider,
            model=summary.model,
            llm_called=summary.llm_called,
            prompt_tokens=summary.prompt_tokens,
            completion_tokens=summary.completion_tokens,
            latency_ms=summary.latency_ms,
        )


class AnswerResponse(BaseModel):
    """Structured grounded answer response with verified citations."""

    question: str
    answer: str
    status: Literal["answered", "insufficient_evidence"]
    citations: list[VerifiedCitationItem] = Field(default_factory=list)
    rejected_citations: list[RejectedCitationItem] = Field(default_factory=list)
    insufficient_evidence_reason: str | None = None
    retrieval: RetrievalMetadataItem
    provider: ProviderMetadataItem

    @classmethod
    def from_answer_result(cls, result: AnswerResult) -> "AnswerResponse":
        """Build AnswerResponse from AnswerResult."""
        if result.retrieval is None or result.provider is None:
            raise ValueError("AnswerResult must include retrieval and provider metadata.")
        return cls(
            question=result.question,
            answer=result.answer,
            status=result.status,
            citations=[VerifiedCitationItem.from_validated(c) for c in result.citations],
            rejected_citations=[
                RejectedCitationItem.from_rejected(r) for r in result.rejected_citations
            ],
            insufficient_evidence_reason=result.insufficient_evidence_reason,
            retrieval=RetrievalMetadataItem.from_summary(result.retrieval),
            provider=ProviderMetadataItem.from_summary(result.provider),
        )
