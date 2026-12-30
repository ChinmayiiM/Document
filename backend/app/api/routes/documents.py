"""Document upload, listing, detail, status, and deletion API routes."""

import uuid

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.demo_guard import (
    enforce_demo_document_delete,
    enforce_demo_document_reindex,
    enforce_demo_document_upload,
)
from app.db.session import get_db
from app.models.document import DocumentStatus
from app.schemas.common import ErrorResponse
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["Documents"])


def get_document_service(settings: Settings = Depends(get_settings)) -> DocumentService:
    """FastAPI dependency returning a configured DocumentService."""
    return DocumentService(settings=settings)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_demo_document_upload)],
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
        status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Upload and extract a document (PDF, DOCX, TXT)",
)
def upload_document(
    file: UploadFile = File(..., description="Document file (.pdf, .docx, or .txt)"),
    db: Session = Depends(get_db),
    service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Validate, store, extract text from, and persist an uploaded document."""
    try:
        doc = service.upload_and_process_document(db=db, upload_file=file)
        return DocumentUploadResponse.from_orm_document(doc)
    finally:
        file.file.close()


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List uploaded documents with pagination",
)
def list_documents(
    page: int = Query(default=1, ge=1, description="1-based page number."),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page."),
    status_filter: DocumentStatus | None = Query(
        default=None,
        alias="status",
        description="Optional processing status filter.",
    ),
    db: Session = Depends(get_db),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """List documents in reverse chronological order without returning full extracted text."""
    documents, total = service.list_documents(
        db=db,
        page=page,
        page_size=page_size,
        status_filter=status_filter,
    )
    return DocumentListResponse.build(
        documents=documents,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    status_code=status.HTTP_200_OK,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="Get document details and extracted content",
)
def get_document_detail(
    document_id: uuid.UUID,
    include_text: bool = Query(
        default=True,
        description="Include raw_text and cleaned_text fields for extracted units.",
    ),
    db: Session = Depends(get_db),
    service: DocumentService = Depends(get_document_service),
) -> DocumentDetailResponse:
    """Retrieve document metadata and ordered extracted content units."""
    doc = service.get_document_detail(db=db, document_id=document_id)
    return DocumentDetailResponse.from_orm_document_detail(doc, include_text=include_text)


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_200_OK,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="Get document processing status",
)
def get_document_status(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    service: DocumentService = Depends(get_document_service),
) -> DocumentStatusResponse:
    """Retrieve the current processing status and extraction diagnostics of a document."""
    doc = service.get_document_status(db=db, document_id=document_id)
    return DocumentStatusResponse.from_orm_document(doc)


@router.post(
    "/{document_id}/reindex",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_demo_document_reindex)],
    responses={
        status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
    },
    summary="Idempotently re-chunk and re-embed a document",
)
def reindex_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    service: DocumentService = Depends(get_document_service),
) -> DocumentStatusResponse:
    """Re-generate chunks and embeddings for an existing document without duplicates."""
    doc = service.reindex_document(db=db, document_id=document_id)
    return DocumentStatusResponse.from_orm_document(doc)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_demo_document_delete)],
    responses={
        status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
    },
    summary="Delete a document, its extracted content, and its stored file",
)
def delete_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Delete a document record (cascading pages, chunks, embeddings) and stored file."""
    deleted_id = service.delete_document(db=db, document_id=document_id)
    return DocumentDeleteResponse(id=deleted_id)
