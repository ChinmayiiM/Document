"""Pydantic schemas for document upload, listing, detail, status, and deletion APIs."""

import math
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.models.document import Document, DocumentPage


def _extract_warnings(doc: Document) -> list[str]:
    meta = doc.metadata_json or {}
    warnings = meta.get("warnings")
    if isinstance(warnings, list):
        return [str(w) for w in warnings]
    return []


def _extract_needs_ocr(doc: Document) -> bool:
    meta = doc.metadata_json or {}
    return bool(meta.get("needs_ocr", False))


def _extract_method(doc: Document) -> str | None:
    meta = doc.metadata_json or {}
    method = meta.get("extraction_method")
    return str(method) if method is not None else None


def _extract_indexing_field(doc: Document, key: str) -> str | None:
    meta = doc.metadata_json or {}
    indexing = meta.get("indexing")
    if isinstance(indexing, dict):
        val = indexing.get(key)
        return str(val) if val is not None else None
    return None


class DocumentPageResponse(BaseModel):
    """Extracted text unit (PDF page, DOCX section, or TXT line range) with source metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    page_number: int = Field(..., description="1-based sequential extracted unit order.")
    source_page_number: int | None = Field(
        default=None,
        description="Actual 1-based page number when supported by the format (PDF only).",
    )
    source_locator: str | None = Field(
        default=None,
        description="Stable source locator (e.g. 'page:1', 'section:1', 'lines:1-50').",
    )
    section_title: str | None = None
    raw_text: str | None = None
    cleaned_text: str | None = None
    char_count: int
    extraction_method: str
    needs_ocr: bool = False
    extraction_warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    @classmethod
    def from_orm_page(
        cls,
        page: DocumentPage,
        *,
        include_text: bool = True,
    ) -> "DocumentPageResponse":
        """Build response schema from a DocumentPage ORM instance."""
        return cls(
            id=page.id,
            page_number=page.page_number,
            source_page_number=page.source_page_number,
            source_locator=page.source_locator,
            section_title=page.section_title,
            raw_text=page.raw_text if include_text else None,
            cleaned_text=page.cleaned_text if include_text else None,
            char_count=page.char_count,
            extraction_method=page.extraction_method,
            needs_ocr=page.needs_ocr,
            extraction_warnings=list(page.extraction_warnings or []),
            metadata=dict(page.metadata_json or {}),
            created_at=page.created_at,
        )


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading, extracting, and indexing a document."""

    id: uuid.UUID
    original_filename: str
    file_type: str = Field(..., description="Normalized file format (pdf, docx, txt).")
    mime_type: str
    file_size_bytes: int
    checksum_sha256: str
    status: str
    page_count: int | None = None
    chunk_count: int = 0
    extraction_method: str | None = None
    indexing_status: str | None = None
    embedding_model: str | None = None
    needs_ocr: bool = False
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime
    processed_at: datetime | None = None

    @classmethod
    def from_orm_document(cls, doc: Document) -> "DocumentUploadResponse":
        """Build upload response schema from a Document ORM instance."""
        return cls(
            id=doc.id,
            original_filename=doc.original_filename,
            file_type=doc.file_extension.lstrip(".").lower(),
            mime_type=doc.mime_type,
            file_size_bytes=doc.file_size_bytes,
            checksum_sha256=doc.checksum_sha256,
            status=doc.status,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            extraction_method=_extract_method(doc),
            indexing_status=_extract_indexing_field(doc, "status"),
            embedding_model=_extract_indexing_field(doc, "embedding_model"),
            needs_ocr=_extract_needs_ocr(doc),
            warnings=_extract_warnings(doc),
            error_message=doc.error_message,
            created_at=doc.created_at,
            processed_at=doc.processed_at,
        )


class DocumentSummaryResponse(BaseModel):
    """Lightweight document summary returned in paginated document listings (no full text)."""

    id: uuid.UUID
    original_filename: str
    file_type: str
    mime_type: str
    file_size_bytes: int
    checksum_sha256: str
    status: str
    page_count: int | None = None
    chunk_count: int = 0
    title: str | None = None
    author: str | None = None
    extraction_method: str | None = None
    indexing_status: str | None = None
    embedding_model: str | None = None
    needs_ocr: bool = False
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None

    @classmethod
    def from_orm_document(cls, doc: Document) -> "DocumentSummaryResponse":
        """Build summary schema from a Document ORM instance."""
        return cls(
            id=doc.id,
            original_filename=doc.original_filename,
            file_type=doc.file_extension.lstrip(".").lower(),
            mime_type=doc.mime_type,
            file_size_bytes=doc.file_size_bytes,
            checksum_sha256=doc.checksum_sha256,
            status=doc.status,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            title=doc.title,
            author=doc.author,
            extraction_method=_extract_method(doc),
            indexing_status=_extract_indexing_field(doc, "status"),
            embedding_model=_extract_indexing_field(doc, "embedding_model"),
            needs_ocr=_extract_needs_ocr(doc),
            warnings=_extract_warnings(doc),
            error_message=doc.error_message,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            processed_at=doc.processed_at,
        )


class DocumentListResponse(BaseModel):
    """Paginated list of document summaries."""

    items: list[DocumentSummaryResponse]
    total: int
    page: int
    page_size: int
    total_pages: int

    @classmethod
    def build(
        cls,
        *,
        documents: list[Document],
        total: int,
        page: int,
        page_size: int,
    ) -> "DocumentListResponse":
        """Construct a paginated DocumentListResponse."""
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return cls(
            items=[DocumentSummaryResponse.from_orm_document(doc) for doc in documents],
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )


class DocumentDetailResponse(DocumentSummaryResponse):
    """Detailed document view including ordered extracted content units."""

    metadata: dict[str, Any] = Field(default_factory=dict)
    pages: list[DocumentPageResponse] = Field(default_factory=list)

    @classmethod
    def from_orm_document_detail(
        cls,
        doc: Document,
        *,
        include_text: bool = True,
    ) -> "DocumentDetailResponse":
        """Build full detail response including ordered extracted units."""
        summary = DocumentSummaryResponse.from_orm_document(doc)
        return cls(
            **summary.model_dump(),
            metadata=dict(doc.metadata_json or {}),
            pages=[
                DocumentPageResponse.from_orm_page(p, include_text=include_text) for p in doc.pages
            ],
        )


class DocumentStatusResponse(BaseModel):
    """Processing status, indexing summary, and diagnostics for a single document."""

    id: uuid.UUID
    status: str
    page_count: int | None = None
    chunk_count: int = 0
    extraction_method: str | None = None
    indexing_status: str | None = None
    embedding_model: str | None = None
    needs_ocr: bool = False
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None

    @classmethod
    def from_orm_document(cls, doc: Document) -> "DocumentStatusResponse":
        """Build status response schema from a Document ORM instance."""
        return cls(
            id=doc.id,
            status=doc.status,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            extraction_method=_extract_method(doc),
            indexing_status=_extract_indexing_field(doc, "status"),
            embedding_model=_extract_indexing_field(doc, "embedding_model"),
            needs_ocr=_extract_needs_ocr(doc),
            warnings=_extract_warnings(doc),
            error_message=doc.error_message,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            processed_at=doc.processed_at,
        )


class DocumentDeleteResponse(BaseModel):
    """Confirmation payload returned after deleting a document and its stored file."""

    id: uuid.UUID
    deleted: bool = True
    message: str = "Document deleted successfully."
