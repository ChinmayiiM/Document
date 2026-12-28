"""Persistent conversation, document association, and multi-turn Q&A orchestration."""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.exceptions import (
    ConflictError,
    DatabaseUnavailableError,
    NotFoundError,
    RequestValidationException,
)
from app.models.conversation import (
    Conversation,
    ConversationDocument,
    Message,
    MessageCitation,
    MessageRole,
    MessageStatus,
)
from app.models.document import Document, DocumentStatus
from app.services.generation.answer_service import (
    AnswerGenerationService,
    AnswerResult,
    ProviderSummary,
    RetrievalSummary,
)

logger = logging.getLogger(__name__)

_NO_ATTACHED_DOCS_ANSWER = (
    "I cannot answer this question because no completed documents are attached to this "
    "conversation. Please attach at least one indexed document and try again."
)
_NO_ATTACHED_DOCS_REASON = "no_attached_documents"


@dataclass(slots=True)
class ConversationSummary:
    """Conversation metadata with aggregated counts and latest activity timestamp."""

    conversation: Conversation
    document_count: int
    message_count: int
    last_message_at: datetime | None


@dataclass(slots=True)
class ConversationDetail:
    """Full conversation metadata including attached documents and counts."""

    conversation: Conversation
    attached_documents: list[Document]
    message_count: int
    last_message_at: datetime | None


@dataclass(slots=True)
class SendMessageResult:
    """Result of sending a question inside a conversation."""

    conversation_id: uuid.UUID
    user_message: Message
    assistant_message: Message
    answer_result: AnswerResult


def format_conversation_history(
    messages: Sequence[Message],
    *,
    max_messages: int,
    max_chars: int,
) -> str | None:
    """Format bounded, chronological recent conversation history for follow-up context.

    Excludes error messages and enforces both message-count and character budgets.
    """
    if max_messages <= 0 or max_chars <= 0:
        return None

    eligible = [
        m
        for m in messages
        if m.status != MessageStatus.ERROR.value
        and m.role in {MessageRole.USER.value, MessageRole.ASSISTANT.value}
        and m.content.strip()
    ]
    if not eligible:
        return None

    # Keep the most recent N eligible messages in chronological order.
    recent = eligible[-max_messages:]

    selected_lines: list[str] = []
    remaining_chars = max_chars
    # Walk newest-to-oldest when trimming to budget, then reverse back to chronological order.
    for msg in reversed(recent):
        role_label = "User" if msg.role == MessageRole.USER.value else "Assistant"
        content = msg.content.strip()
        prefix = f"{role_label}: "
        line = f"{prefix}{content}"

        if len(line) <= remaining_chars:
            selected_lines.append(line)
            remaining_chars -= len(line) + 1  # account for newline
        else:
            # Truncate only if nothing has been added yet and room exists for useful context.
            if not selected_lines and remaining_chars > len(prefix) + 20:
                allowed = remaining_chars - len(prefix) - 3
                selected_lines.append(f"{prefix}{content[:allowed]}...")
            break

    if not selected_lines:
        return None

    selected_lines.reverse()
    return "\n".join(selected_lines)


class ConversationService:
    """Manage persistent conversations, document links, and grounded multi-turn chat."""

    def __init__(
        self,
        settings: Settings,
        *,
        answer_service: AnswerGenerationService | None = None,
    ) -> None:
        self.settings = settings
        self.answer_service = answer_service or AnswerGenerationService(settings=settings)

    def _normalize_title(self, title: str | None) -> str:
        if title is None:
            return "New Conversation"
        cleaned = title.strip()
        if not cleaned:
            raise RequestValidationException("Conversation title cannot be empty.")
        if len(cleaned) > self.settings.conversation_max_title_length:
            raise RequestValidationException(
                f"Conversation title exceeds {self.settings.conversation_max_title_length} "
                "characters."
            )
        return cleaned

    def _get_conversation_or_404(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> Conversation:
        stmt = select(Conversation).where(Conversation.id == conversation_id)
        if for_update:
            stmt = stmt.with_for_update()
        conv = db.execute(stmt).scalar_one_or_none()
        if conv is None:
            raise NotFoundError(f"Conversation '{conversation_id}' not found.")
        return conv

    def _validate_and_fetch_documents_for_attachment(
        self,
        db: Session,
        document_ids: Sequence[uuid.UUID],
    ) -> list[Document]:
        if not document_ids:
            raise RequestValidationException("At least one document_id must be provided.")

        # Deduplicate while preserving input order.
        unique_ids = list(dict.fromkeys(document_ids))
        if len(unique_ids) != len(document_ids):
            raise RequestValidationException(
                "Duplicate document IDs provided in the same request."
            )

        docs = (
            db.execute(select(Document).where(Document.id.in_(unique_ids)))
            .scalars()
            .all()
        )
        by_id = {doc.id: doc for doc in docs}

        missing = [str(doc_id) for doc_id in unique_ids if doc_id not in by_id]
        if missing:
            raise NotFoundError(
                f"Referenced document(s) not found: {', '.join(missing)}.",
                details={"missing_document_ids": missing},
            )

        incomplete = [
            {
                "document_id": str(doc.id),
                "status": doc.status,
                "chunk_count": doc.chunk_count,
            }
            for doc in docs
            if doc.status != DocumentStatus.COMPLETED.value or doc.chunk_count <= 0
        ]
        if incomplete:
            raise RequestValidationException(
                "Only completed and indexed documents with chunks can be attached to a "
                "conversation.",
                details={"invalid_documents": incomplete},
            )

        return [by_id[doc_id] for doc_id in unique_ids]

    def create_conversation(
        self,
        db: Session,
        *,
        title: str | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> ConversationDetail:
        """Create a new conversation with explicit document scoping."""
        normalized_title = self._normalize_title(title)
        docs_to_attach: list[Document] = []
        if document_ids:
            docs_to_attach = self._validate_and_fetch_documents_for_attachment(db, document_ids)

        conv = Conversation(
            title=normalized_title,
            scope_all_documents=False,
        )
        try:
            db.add(conv)
            db.flush()
            for doc in docs_to_attach:
                db.add(
                    ConversationDocument(
                        conversation_id=conv.id,
                        document_id=doc.id,
                    )
                )
            db.commit()
            db.refresh(conv)
        except IntegrityError as exc:
            db.rollback()
            raise ConflictError(
                "Could not create conversation due to a constraint conflict."
            ) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while creating conversation.")
            raise DatabaseUnavailableError("Failed to create conversation.") from exc

        return ConversationDetail(
            conversation=conv,
            attached_documents=docs_to_attach,
            message_count=0,
            last_message_at=None,
        )

    def list_conversations(
        self,
        db: Session,
        *,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[ConversationSummary], int]:
        """List conversations ordered by most recent update with aggregated counts."""
        total = db.execute(select(func.count(Conversation.id))).scalar_one()

        doc_count_sq = (
            select(func.count(ConversationDocument.document_id))
            .where(ConversationDocument.conversation_id == Conversation.id)
            .correlate(Conversation)
            .scalar_subquery()
            .label("document_count")
        )
        msg_count_sq = (
            select(func.count(Message.id))
            .where(Message.conversation_id == Conversation.id)
            .correlate(Conversation)
            .scalar_subquery()
            .label("message_count")
        )
        last_msg_sq = (
            select(func.max(Message.created_at))
            .where(Message.conversation_id == Conversation.id)
            .correlate(Conversation)
            .scalar_subquery()
            .label("last_message_at")
        )

        offset = (page - 1) * page_size
        stmt = (
            select(Conversation, doc_count_sq, msg_count_sq, last_msg_sq)
            .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
            .offset(offset)
            .limit(page_size)
        )
        rows = db.execute(stmt).all()
        summaries = [
            ConversationSummary(
                conversation=row[0],
                document_count=int(row[1] or 0),
                message_count=int(row[2] or 0),
                last_message_at=row[3],
            )
            for row in rows
        ]
        return summaries, int(total)

    def get_conversation_detail(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> ConversationDetail:
        """Retrieve conversation metadata, attached documents, and message stats."""
        conv = self._get_conversation_or_404(db, conversation_id)
        attached_docs = self.list_attached_documents(db, conversation_id)
        stats = db.execute(
            select(func.count(Message.id), func.max(Message.created_at)).where(
                Message.conversation_id == conversation_id
            )
        ).one()
        return ConversationDetail(
            conversation=conv,
            attached_documents=attached_docs,
            message_count=int(stats[0] or 0),
            last_message_at=stats[1],
        )

    def rename_conversation(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        *,
        title: str,
    ) -> ConversationDetail:
        """Update a conversation's title."""
        conv = self._get_conversation_or_404(db, conversation_id)
        conv.title = self._normalize_title(title)
        conv.updated_at = datetime.now(UTC)
        try:
            db.commit()
            db.refresh(conv)
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while renaming conversation.")
            raise DatabaseUnavailableError("Failed to rename conversation.") from exc
        return self.get_conversation_detail(db, conversation_id)

    def delete_conversation(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> uuid.UUID:
        """Delete a conversation and cascade its links, messages, and citations.

        Original documents, chunks, and embeddings are never modified or deleted.
        """
        conv = self._get_conversation_or_404(db, conversation_id)
        try:
            db.delete(conv)
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while deleting conversation.")
            raise DatabaseUnavailableError("Failed to delete conversation.") from exc
        return conversation_id

    def list_attached_documents(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> list[Document]:
        """Return documents currently attached to a conversation in attachment order."""
        self._get_conversation_or_404(db, conversation_id)
        stmt = (
            select(Document)
            .join(ConversationDocument, ConversationDocument.document_id == Document.id)
            .where(ConversationDocument.conversation_id == conversation_id)
            .order_by(ConversationDocument.created_at.asc(), Document.original_filename.asc())
        )
        return list(db.execute(stmt).scalars().all())

    def attach_documents(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        *,
        document_ids: Sequence[uuid.UUID],
    ) -> list[Document]:
        """Attach one or more completed, indexed documents to a conversation."""
        conv = self._get_conversation_or_404(db, conversation_id, for_update=True)
        docs_to_attach = self._validate_and_fetch_documents_for_attachment(db, document_ids)

        existing_ids = set(
            db.execute(
                select(ConversationDocument.document_id).where(
                    ConversationDocument.conversation_id == conversation_id
                )
            )
            .scalars()
            .all()
        )
        duplicates = [str(doc.id) for doc in docs_to_attach if doc.id in existing_ids]
        if duplicates:
            raise ConflictError(
                f"Document(s) already attached to this conversation: {', '.join(duplicates)}.",
                details={"duplicate_document_ids": duplicates},
            )

        try:
            for doc in docs_to_attach:
                db.add(
                    ConversationDocument(
                        conversation_id=conv.id,
                        document_id=doc.id,
                    )
                )
            conv.updated_at = datetime.now(UTC)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise ConflictError(
                "One or more documents are already attached to this conversation."
            ) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while attaching documents.")
            raise DatabaseUnavailableError("Failed to attach documents.") from exc

        return self.list_attached_documents(db, conversation_id)

    def detach_document(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> uuid.UUID:
        """Remove a document association without deleting the underlying document."""
        conv = self._get_conversation_or_404(db, conversation_id)
        link = db.execute(
            select(ConversationDocument).where(
                ConversationDocument.conversation_id == conversation_id,
                ConversationDocument.document_id == document_id,
            )
        ).scalar_one_or_none()
        if link is None:
            raise NotFoundError(
                f"Document '{document_id}' is not attached to conversation '{conversation_id}'."
            )

        try:
            db.delete(link)
            conv.updated_at = datetime.now(UTC)
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while detaching document.")
            raise DatabaseUnavailableError("Failed to detach document.") from exc
        return document_id

    def list_messages(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        *,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[Message], int]:
        """List conversation messages in chronological order with eager-loaded citations."""
        self._get_conversation_or_404(db, conversation_id)
        total = db.execute(
            select(func.count(Message.id)).where(Message.conversation_id == conversation_id)
        ).scalar_one()

        offset = (page - 1) * page_size
        stmt = (
            select(Message)
            .options(selectinload(Message.citations))
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.sequence_number.asc())
            .offset(offset)
            .limit(page_size)
        )
        messages = list(db.execute(stmt).scalars().all())
        return messages, int(total)

    def send_message(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        *,
        question: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> SendMessageResult:
        """Process a user question inside a conversation and persist both turns atomically."""
        cleaned_question = self.answer_service._normalize_question(question)

        # Lock conversation row to serialize sequence_number allocation safely.
        conv = self._get_conversation_or_404(db, conversation_id, for_update=True)

        attached_doc_ids = list(
            db.execute(
                select(ConversationDocument.document_id).where(
                    ConversationDocument.conversation_id == conversation_id
                )
            )
            .scalars()
            .all()
        )

        # Next sequence numbers for user and assistant messages.
        current_max_seq = db.execute(
            select(func.coalesce(func.max(Message.sequence_number), 0)).where(
                Message.conversation_id == conversation_id
            )
        ).scalar_one()
        next_seq = int(current_max_seq) + 1

        if not attached_doc_ids:
            # Never search across all documents when a conversation has no attached documents,
            # and do not call Gemini unnecessarily.
            answer_result = AnswerResult(
                question=cleaned_question,
                answer=_NO_ATTACHED_DOCS_ANSWER,
                status="insufficient_evidence",
                citations=[],
                rejected_citations=[],
                insufficient_evidence_reason=_NO_ATTACHED_DOCS_REASON,
                retrieval=RetrievalSummary(
                    top_k=top_k or self.settings.retrieval_top_k,
                    min_similarity=(
                        min_similarity
                        if min_similarity is not None
                        else self.settings.retrieval_min_score
                    ),
                    retrieved_chunks_count=0,
                    context_chunks_count=0,
                    context_chars=0,
                    truncated_chunks_count=0,
                    embedding_model=self.settings.embedding_model,
                ),
                provider=ProviderSummary(
                    provider=self.answer_service.llm_provider.provider_name,
                    model=self.answer_service.llm_provider.model_name,
                    llm_called=False,
                ),
            )
        else:
            # Load bounded recent conversation history for follow-up disambiguation only.
            recent_messages = (
                db.execute(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.sequence_number.desc())
                    .limit(max(self.settings.conversation_history_max_messages * 2, 1))
                )
                .scalars()
                .all()
            )
            recent_messages.reverse()
            history_text = format_conversation_history(
                recent_messages,
                max_messages=self.settings.conversation_history_max_messages,
                max_chars=self.settings.conversation_history_max_chars,
            )

            # Reuse Phase 5 AnswerGenerationService; any error propagates before persisting.
            try:
                answer_result = self.answer_service.generate_answer(
                    db=db,
                    question=cleaned_question,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    document_ids=attached_doc_ids,
                    conversation_history=history_text,
                )
            except Exception:
                db.rollback()
                raise

        user_msg = Message(
            conversation_id=conv.id,
            role=MessageRole.USER.value,
            content=cleaned_question,
            sequence_number=next_seq,
            status=MessageStatus.COMPLETED.value,
            metadata_json={},
        )

        assistant_status = (
            MessageStatus.COMPLETED.value
            if answer_result.status == "answered"
            else MessageStatus.INSUFFICIENT_EVIDENCE.value
        )
        assistant_metadata = {
            "insufficient_evidence_reason": answer_result.insufficient_evidence_reason,
            "rejected_citations_count": len(answer_result.rejected_citations),
            "retrieval": (
                {
                    "top_k": answer_result.retrieval.top_k,
                    "min_similarity": answer_result.retrieval.min_similarity,
                    "retrieved_chunks_count": answer_result.retrieval.retrieved_chunks_count,
                    "context_chunks_count": answer_result.retrieval.context_chunks_count,
                    "context_chars": answer_result.retrieval.context_chars,
                    "truncated_chunks_count": answer_result.retrieval.truncated_chunks_count,
                    "embedding_model": answer_result.retrieval.embedding_model,
                }
                if answer_result.retrieval
                else None
            ),
            "provider": (
                {
                    "provider": answer_result.provider.provider,
                    "model": answer_result.provider.model,
                    "llm_called": answer_result.provider.llm_called,
                    "prompt_tokens": answer_result.provider.prompt_tokens,
                    "completion_tokens": answer_result.provider.completion_tokens,
                    "latency_ms": answer_result.provider.latency_ms,
                }
                if answer_result.provider
                else None
            ),
        }

        assistant_msg = Message(
            conversation_id=conv.id,
            role=MessageRole.ASSISTANT.value,
            content=answer_result.answer,
            sequence_number=next_seq + 1,
            status=assistant_status,
            model_name=answer_result.provider.model if answer_result.provider else None,
            metadata_json=assistant_metadata,
        )

        try:
            db.add(user_msg)
            db.add(assistant_msg)
            db.flush()

            # Persist ONLY validated citations; never persist rejected or fabricated citations.
            for idx, citation in enumerate(answer_result.citations, start=1):
                supporting_passage = (citation.excerpt or "").strip() or (
                    citation.source_locator or f"chunk:{citation.chunk_index}"
                )
                db.add(
                    MessageCitation(
                        message_id=assistant_msg.id,
                        document_id=citation.document_id,
                        chunk_id=citation.chunk_id,
                        citation_index=idx,
                        source_id=citation.source_id,
                        document_name=citation.filename,
                        page_number=citation.source_page_number,
                        source_locator=citation.source_locator,
                        section_title=citation.section_title,
                        supporting_passage=supporting_passage,
                        relevance_score=citation.similarity,
                        is_verified=True,
                    )
                )

            conv.updated_at = datetime.now(UTC)
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while persisting conversation turn.")
            raise DatabaseUnavailableError("Failed to save conversation messages.") from exc

        # Reload assistant message with citations populated cleanly.
        reloaded_assistant = (
            db.execute(
                select(Message)
                .options(selectinload(Message.citations))
                .where(Message.id == assistant_msg.id)
            )
            .scalar_one()
        )
        db.refresh(user_msg)

        logger.info(
            "Conversation turn persisted (conv_id=%s, status=%s, citations=%d, rejected=%d).",
            conv.id,
            assistant_status,
            len(answer_result.citations),
            len(answer_result.rejected_citations),
        )
        return SendMessageResult(
            conversation_id=conv.id,
            user_message=user_msg,
            assistant_message=reloaded_assistant,
            answer_result=answer_result,
        )
