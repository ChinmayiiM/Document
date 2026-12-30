"""Persistent conversation, document association, and chat history API routes."""

import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.demo_guard import (
    enforce_demo_conversation_delete,
    enforce_demo_conversation_detach,
)
from app.db.session import get_db
from app.schemas.common import ErrorResponse
from app.schemas.conversation import (
    AttachDocumentsRequest,
    ConversationCreateRequest,
    ConversationDeleteResponse,
    ConversationDetailResponse,
    ConversationDocumentDetachResponse,
    ConversationDocumentItem,
    ConversationDocumentListResponse,
    ConversationListResponse,
    ConversationMessageCreateResponse,
    ConversationMessageListResponse,
    ConversationMessageRequest,
    ConversationRenameRequest,
)
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


def get_conversation_service(settings: Settings = Depends(get_settings)) -> ConversationService:
    """FastAPI dependency returning a configured ConversationService."""
    return ConversationService(settings=settings)


@router.post(
    "",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Create a new conversation",
)
def create_conversation(
    payload: ConversationCreateRequest,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetailResponse:
    """Create an explicitly scoped conversation, optionally attaching completed documents."""
    detail = service.create_conversation(
        db=db,
        title=payload.title,
        document_ids=payload.document_ids,
    )
    return ConversationDetailResponse.from_detail(detail)


@router.get(
    "",
    response_model=ConversationListResponse,
    status_code=status.HTTP_200_OK,
    summary="List conversations with pagination",
)
def list_conversations(
    page: int = Query(default=1, ge=1, description="1-based page number."),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page."),
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    """List conversations ordered by most recent activity without returning document contents."""
    summaries, total = service.list_conversations(db=db, page=page, page_size=page_size)
    return ConversationListResponse.build(
        summaries=summaries,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_200_OK,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="Get conversation details and attached documents",
)
def get_conversation(
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetailResponse:
    """Retrieve metadata, counts, and attached documents for a conversation."""
    detail = service.get_conversation_detail(db=db, conversation_id=conversation_id)
    return ConversationDetailResponse.from_detail(detail)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Rename a conversation",
)
def rename_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationRenameRequest,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetailResponse:
    """Update the title of an existing conversation."""
    detail = service.rename_conversation(
        db=db,
        conversation_id=conversation_id,
        title=payload.title,
    )
    return ConversationDetailResponse.from_detail(detail)


@router.delete(
    "/{conversation_id}",
    response_model=ConversationDeleteResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_demo_conversation_delete)],
    responses={
        status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
    },
    summary="Delete a conversation and its messages/citations",
)
def delete_conversation(
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDeleteResponse:
    """Delete a conversation, cascading its messages, citations, and document links only."""
    deleted_id = service.delete_conversation(db=db, conversation_id=conversation_id)
    return ConversationDeleteResponse(id=deleted_id)


@router.post(
    "/{conversation_id}/documents",
    response_model=ConversationDocumentListResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_409_CONFLICT: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Attach one or more completed documents to a conversation",
)
def attach_documents(
    conversation_id: uuid.UUID,
    payload: AttachDocumentsRequest,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDocumentListResponse:
    """Validate and attach completed, indexed documents to the conversation."""
    docs = service.attach_documents(
        db=db,
        conversation_id=conversation_id,
        document_ids=payload.document_ids,
    )
    items = [ConversationDocumentItem.from_orm_document(d) for d in docs]
    return ConversationDocumentListResponse(
        conversation_id=conversation_id,
        documents=items,
        total=len(items),
    )


@router.get(
    "/{conversation_id}/documents",
    response_model=ConversationDocumentListResponse,
    status_code=status.HTTP_200_OK,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="List documents attached to a conversation",
)
def list_attached_documents(
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDocumentListResponse:
    """Return all documents currently associated with the conversation."""
    docs = service.list_attached_documents(db=db, conversation_id=conversation_id)
    items = [ConversationDocumentItem.from_orm_document(d) for d in docs]
    return ConversationDocumentListResponse(
        conversation_id=conversation_id,
        documents=items,
        total=len(items),
    )


@router.delete(
    "/{conversation_id}/documents/{document_id}",
    response_model=ConversationDocumentDetachResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_demo_conversation_detach)],
    responses={
        status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
    },
    summary="Remove a document association from a conversation",
)
def detach_document(
    conversation_id: uuid.UUID,
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDocumentDetachResponse:
    """Detach a document from the conversation without deleting the underlying document."""
    detached_id = service.detach_document(
        db=db,
        conversation_id=conversation_id,
        document_id=document_id,
    )
    return ConversationDocumentDetachResponse(
        conversation_id=conversation_id,
        document_id=detached_id,
    )


@router.get(
    "/{conversation_id}/messages",
    response_model=ConversationMessageListResponse,
    status_code=status.HTTP_200_OK,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="Retrieve chronological conversation message history with citations",
)
def list_messages(
    conversation_id: uuid.UUID,
    page: int = Query(default=1, ge=1, description="1-based page number."),
    page_size: int = Query(default=50, ge=1, le=200, description="Messages per page."),
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationMessageListResponse:
    """List persisted user and assistant messages in chronological order."""
    messages, total = service.list_messages(
        db=db,
        conversation_id=conversation_id,
        page=page,
        page_size=page_size,
    )
    return ConversationMessageListResponse.build(
        conversation_id=conversation_id,
        messages=messages,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationMessageCreateResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
        status.HTTP_502_BAD_GATEWAY: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Ask a grounded question in a conversation and persist the turn",
)
def send_message(
    conversation_id: uuid.UUID,
    payload: ConversationMessageRequest,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationMessageCreateResponse:
    """Retrieve from attached documents only, invoke Gemini, validate citations, and persist."""
    result = service.send_message(
        db=db,
        conversation_id=conversation_id,
        question=payload.question,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
    )
    return ConversationMessageCreateResponse.from_send_result(result)
