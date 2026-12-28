"""Pydantic request and response schemas for persistent conversations and chat history."""

import math
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.conversation import Message, MessageCitation
from app.models.document import Document
from app.schemas.answer import (
    ProviderMetadataItem,
    RejectedCitationItem,
    RetrievalMetadataItem,
)
from app.services.conversation_service import (
    ConversationDetail,
    ConversationSummary,
    SendMessageResult,
)


class ConversationCreateRequest(BaseModel):
    """Request body to create a new conversation."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(
        default=None,
        max_length=255,
        description="Optional conversation title (defaults to 'New Conversation').",
    )
    document_ids: list[uuid.UUID] = Field(
        default_factory=list,
        description="Optional completed document UUIDs to attach immediately.",
    )


class ConversationRenameRequest(BaseModel):
    """Request body to rename an existing conversation."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=255, description="New conversation title.")

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title cannot be empty or whitespace only.")
        return cleaned


class AttachDocumentsRequest(BaseModel):
    """Request body to attach one or more completed documents to a conversation."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[uuid.UUID] = Field(
        ...,
        min_length=1,
        description="List of completed, indexed document UUIDs to attach.",
    )


class ConversationMessageRequest(BaseModel):
    """Request body to submit a question inside a persistent conversation."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=1,
        description="Natural-language question grounded in the conversation's attached documents.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Optional maximum number of retrieved chunks.",
    )
    min_similarity: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum cosine similarity threshold in [0.0, 1.0].",
    )

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace only.")
        return cleaned


class ConversationDocumentItem(BaseModel):
    """Compact summary of a document attached to a conversation."""

    id: uuid.UUID
    original_filename: str
    file_type: str
    status: str
    page_count: int | None = None
    chunk_count: int
    created_at: datetime

    @classmethod
    def from_orm_document(cls, doc: Document) -> "ConversationDocumentItem":
        """Build summary item from a Document ORM row."""
        return cls(
            id=doc.id,
            original_filename=doc.original_filename,
            file_type=doc.file_extension.lstrip("."),
            status=doc.status,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            created_at=doc.created_at,
        )


class ConversationSummaryResponse(BaseModel):
    """Conversation metadata returned in paginated listings."""

    id: uuid.UUID
    title: str
    scope_all_documents: bool
    document_count: int
    message_count: int
    last_message_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_summary(cls, item: ConversationSummary) -> "ConversationSummaryResponse":
        """Build response schema from ConversationSummary dataclass."""
        conv = item.conversation
        return cls(
            id=conv.id,
            title=conv.title,
            scope_all_documents=conv.scope_all_documents,
            document_count=item.document_count,
            message_count=item.message_count,
            last_message_at=item.last_message_at,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )


class ConversationListResponse(BaseModel):
    """Paginated list of conversations."""

    items: list[ConversationSummaryResponse]
    total: int
    page: int
    page_size: int
    total_pages: int

    @classmethod
    def build(
        cls,
        *,
        summaries: list[ConversationSummary],
        total: int,
        page: int,
        page_size: int,
    ) -> "ConversationListResponse":
        """Build paginated ConversationListResponse."""
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return cls(
            items=[ConversationSummaryResponse.from_summary(s) for s in summaries],
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )


class ConversationDetailResponse(BaseModel):
    """Detailed conversation metadata including attached documents."""

    id: uuid.UUID
    title: str
    scope_all_documents: bool
    document_count: int
    message_count: int
    last_message_at: datetime | None = None
    attached_documents: list[ConversationDocumentItem]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_detail(cls, detail: ConversationDetail) -> "ConversationDetailResponse":
        """Build response schema from ConversationDetail dataclass."""
        conv = detail.conversation
        return cls(
            id=conv.id,
            title=conv.title,
            scope_all_documents=conv.scope_all_documents,
            document_count=len(detail.attached_documents),
            message_count=detail.message_count,
            last_message_at=detail.last_message_at,
            attached_documents=[
                ConversationDocumentItem.from_orm_document(d) for d in detail.attached_documents
            ],
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )


class ConversationDeleteResponse(BaseModel):
    """Confirmation returned after deleting a conversation."""

    id: uuid.UUID
    deleted: bool = True
    message: str = "Conversation deleted successfully. Associated documents were preserved."


class ConversationDocumentListResponse(BaseModel):
    """List of documents currently attached to a conversation."""

    conversation_id: uuid.UUID
    documents: list[ConversationDocumentItem]
    total: int


class ConversationDocumentDetachResponse(BaseModel):
    """Confirmation returned after detaching a document from a conversation."""

    conversation_id: uuid.UUID
    document_id: uuid.UUID
    detached: bool = True
    message: str = "Document detached from conversation. Original document was preserved."


class MessageCitationItem(BaseModel):
    """Persisted server-verified citation belonging to an assistant message."""

    id: uuid.UUID
    citation_index: int
    source_id: str | None = None
    document_id: uuid.UUID
    chunk_id: uuid.UUID
    document_name: str
    source_page_number: int | None = Field(
        default=None,
        description="1-based PDF page number when applicable; null for DOCX/TXT.",
    )
    source_locator: str | None = Field(
        default=None,
        description="Exact stored source locator (e.g. 'page:4', 'section:1:paragraphs:0-2').",
    )
    section_title: str | None = None
    supporting_passage: str
    relevance_score: float | None = None
    is_verified: bool
    created_at: datetime

    @classmethod
    def from_orm_citation(cls, c: MessageCitation) -> "MessageCitationItem":
        """Build citation response from MessageCitation ORM row."""
        return cls(
            id=c.id,
            citation_index=c.citation_index,
            source_id=c.source_id,
            document_id=c.document_id,
            chunk_id=c.chunk_id,
            document_name=c.document_name,
            source_page_number=c.page_number,
            source_locator=c.source_locator,
            section_title=c.section_title,
            supporting_passage=c.supporting_passage,
            relevance_score=c.relevance_score,
            is_verified=c.is_verified,
            created_at=c.created_at,
        )


class ConversationMessageItem(BaseModel):
    """Persisted user or assistant message with its verified citations."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str
    content: str
    sequence_number: int
    status: str
    model_name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    citations: list[MessageCitationItem] = Field(default_factory=list)
    created_at: datetime

    @classmethod
    def from_orm_message(cls, m: Message) -> "ConversationMessageItem":
        """Build message response from Message ORM row."""
        return cls(
            id=m.id,
            conversation_id=m.conversation_id,
            role=m.role,
            content=m.content,
            sequence_number=m.sequence_number,
            status=m.status,
            model_name=m.model_name,
            metadata=m.metadata_json or {},
            citations=[MessageCitationItem.from_orm_citation(c) for c in m.citations],
            created_at=m.created_at,
        )


class ConversationMessageListResponse(BaseModel):
    """Paginated chronological message history for a conversation."""

    conversation_id: uuid.UUID
    items: list[ConversationMessageItem]
    total: int
    page: int
    page_size: int
    total_pages: int

    @classmethod
    def build(
        cls,
        *,
        conversation_id: uuid.UUID,
        messages: list[Message],
        total: int,
        page: int,
        page_size: int,
    ) -> "ConversationMessageListResponse":
        """Build paginated ConversationMessageListResponse."""
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return cls(
            conversation_id=conversation_id,
            items=[ConversationMessageItem.from_orm_message(m) for m in messages],
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )


class ConversationMessageCreateResponse(BaseModel):
    """Persisted user/assistant turn returned after generating a grounded answer."""

    conversation_id: uuid.UUID
    user_message: ConversationMessageItem
    assistant_message: ConversationMessageItem
    rejected_citations: list[RejectedCitationItem] = Field(default_factory=list)
    insufficient_evidence_reason: str | None = None
    retrieval: RetrievalMetadataItem
    provider: ProviderMetadataItem

    @classmethod
    def from_send_result(cls, result: SendMessageResult) -> "ConversationMessageCreateResponse":
        """Build response schema from SendMessageResult dataclass."""
        ans = result.answer_result
        if ans.retrieval is None or ans.provider is None:
            raise ValueError("AnswerResult must include retrieval and provider metadata.")
        return cls(
            conversation_id=result.conversation_id,
            user_message=ConversationMessageItem.from_orm_message(result.user_message),
            assistant_message=ConversationMessageItem.from_orm_message(result.assistant_message),
            rejected_citations=[
                RejectedCitationItem.from_rejected(r) for r in ans.rejected_citations
            ],
            insufficient_evidence_reason=ans.insufficient_evidence_reason,
            retrieval=RetrievalMetadataItem.from_summary(ans.retrieval),
            provider=ProviderMetadataItem.from_summary(ans.provider),
        )
