"""Document ingestion, extraction, indexing orchestration, and lifecycle management service."""

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import UTC, datetime
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.exceptions import (
    DatabaseUnavailableError,
    IndexingError,
    NotFoundError,
)
from app.models.document import Document, DocumentPage, DocumentStatus
from app.services.document_storage_service import DocumentStorageService, StoredDocumentFile
from app.services.extraction.base import ExtractionResult
from app.services.extraction.extraction_factory import ExtractionFactory
from app.services.indexing_service import DocumentIndexingService

logger = logging.getLogger(__name__)


class DocumentService:
    """Coordinate document upload, storage, extraction, indexing, status tracking, and CRUD."""

    def __init__(
        self,
        settings: Settings,
        storage_service: DocumentStorageService | None = None,
        extraction_factory: ExtractionFactory | None = None,
        indexing_service: DocumentIndexingService | None = None,
    ) -> None:
        self.settings = settings
        self.storage_service = storage_service or DocumentStorageService(settings)
        self.extraction_factory = extraction_factory or ExtractionFactory(settings)
        self.indexing_service = indexing_service or DocumentIndexingService(settings)

    def _run_extraction_with_timeout(
        self,
        *,
        file_path: Path,
        file_extension: str,
    ) -> ExtractionResult:
        """Run the format-specific extractor under a strict wall-clock timeout."""
        extractor = self.extraction_factory.get_extractor(file_extension)
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="doc-extract")
        future = executor.submit(extractor.extract, file_path)
        try:
            return future.result(timeout=self.settings.extraction_timeout_seconds)
        except FuturesTimeoutError:
            future.cancel()
            return ExtractionResult(
                success=False,
                extraction_method=extractor.extraction_method,
                error_message=(
                    f"Document extraction timed out after "
                    f"{int(self.settings.extraction_timeout_seconds)} seconds."
                ),
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _mark_document_failed(
        self,
        db: Session,
        document_id: uuid.UUID,
        error_message: str,
        *,
        extraction_method: str | None = None,
    ) -> Document | None:
        """Safely transition a document to failed status so it never stays stuck in processing."""
        try:
            db.rollback()
            doc = db.get(Document, document_id)
            if doc is None:
                return None
            doc.status = DocumentStatus.FAILED.value
            doc.error_message = error_message[:1000]
            doc.processed_at = datetime.now(UTC)
            meta = dict(doc.metadata_json or {})
            if extraction_method:
                meta["extraction_method"] = extraction_method
            doc.metadata_json = meta
            db.commit()
            db.refresh(doc)
            return doc
        except SQLAlchemyError:
            db.rollback()
            logger.error("Failed to record failed status for document %s.", document_id)
            return None

    def upload_and_process_document(self, db: Session, upload_file: UploadFile) -> Document:
        """Validate, store, register, extract, chunk, embed, and persist a newly uploaded doc."""
        document_id = uuid.uuid4()
        stored: StoredDocumentFile = self.storage_service.save_uploaded_stream(
            document_id=document_id,
            file_stream=upload_file.file,
            raw_filename=upload_file.filename,
            declared_mime_type=upload_file.content_type,
        )

        # Step 1: Create initial metadata record with status = 'uploaded'.
        doc = Document(
            id=stored.document_id,
            original_filename=stored.original_filename,
            stored_filename=stored.stored_filename,
            storage_path=stored.relative_storage_path,
            mime_type=stored.mime_type,
            file_extension=stored.file_extension,
            file_size_bytes=stored.file_size_bytes,
            checksum_sha256=stored.checksum_sha256,
            status=DocumentStatus.UPLOADED.value,
            page_count=None,
            chunk_count=0,
            metadata_json={},
        )
        try:
            db.add(doc)
            db.commit()
            db.refresh(doc)
        except SQLAlchemyError as exc:
            db.rollback()
            self.storage_service.delete_immediately(
                document_id=stored.document_id,
                relative_storage_path=stored.relative_storage_path,
            )
            logger.error("Database failure while registering uploaded document %s.", document_id)
            raise DatabaseUnavailableError(
                "Failed to persist uploaded document metadata."
            ) from exc

        # Step 2: Transition to 'processing' before running extraction & indexing.
        try:
            doc.status = DocumentStatus.PROCESSING.value
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            self._mark_document_failed(
                db,
                document_id,
                "Failed to transition document to processing state.",
            )
            raise DatabaseUnavailableError(
                "Failed to update document processing status."
            ) from exc

        # Step 3: Run extraction under timeout safeguard.
        try:
            extraction_result = self._run_extraction_with_timeout(
                file_path=stored.absolute_path,
                file_extension=stored.file_extension,
            )
        except Exception:
            logger.exception("Unexpected extraction error for document %s.", document_id)
            failed_doc = self._mark_document_failed(
                db,
                document_id,
                "An unexpected error occurred during document text extraction.",
            )
            if failed_doc is None:
                raise DatabaseUnavailableError(
                    "Document extraction failed and status could not be updated."
                ) from None
            return failed_doc

        # Step 4: Handle extraction failure cleanly.
        if not extraction_result.success:
            error_msg = extraction_result.error_message or "Document text extraction failed."
            logger.warning("Extraction failed for document %s: %s", document_id, error_msg)
            failed_doc = self._mark_document_failed(
                db,
                document_id,
                error_msg,
                extraction_method=extraction_result.extraction_method,
            )
            if failed_doc is None:
                raise DatabaseUnavailableError(
                    "Document extraction failed and status could not be persisted."
                )
            return failed_doc

        # Step 5: Persist extracted pages (status stays 'processing' until indexing finishes).
        try:
            page_rows = [
                DocumentPage(
                    document_id=doc.id,
                    page_number=unit.unit_index,
                    source_page_number=unit.page_number,
                    source_locator=unit.source_locator,
                    section_title=unit.section_title,
                    raw_text=unit.raw_text,
                    cleaned_text=unit.cleaned_text,
                    char_count=unit.char_count,
                    extraction_method=unit.extraction_method,
                    needs_ocr=unit.needs_ocr,
                    extraction_warnings=list(unit.warnings),
                    metadata_json=dict(unit.metadata),
                )
                for unit in extraction_result.units
            ]
            if page_rows:
                db.add_all(page_rows)

            doc.page_count = extraction_result.page_count
            doc.title = extraction_result.title
            doc.author = extraction_result.author
            doc.error_message = None
            doc.metadata_json = {
                "extraction_method": extraction_result.extraction_method,
                "warnings": list(extraction_result.warnings),
                "needs_ocr": extraction_result.needs_ocr,
                "extracted_unit_count": len(page_rows),
                "extraction_details": dict(extraction_result.metadata),
            }
            db.commit()
        except SQLAlchemyError:
            logger.exception("Database failure persisting extracted pages for %s.", document_id)
            failed_doc = self._mark_document_failed(
                db,
                document_id,
                "Failed to persist extracted document content to PostgreSQL.",
                extraction_method=extraction_result.extraction_method,
            )
            if failed_doc is None:
                raise DatabaseUnavailableError(
                    "Failed to persist extracted document content."
                ) from None
            return failed_doc

        # Step 6: Run chunking, embedding generation, and pgvector persistence.
        try:
            indexing_result = self.indexing_service.index_document(db=db, document_id=doc.id)
        except IndexingError as exc:
            logger.warning("Indexing failed for document %s: %s", document_id, exc.message)
            failed_doc = self._mark_document_failed(
                db,
                document_id,
                exc.message,
                extraction_method=extraction_result.extraction_method,
            )
            if failed_doc is None:
                raise DatabaseUnavailableError(
                    "Document indexing failed and status could not be updated."
                ) from None
            return failed_doc
        except Exception:
            logger.exception("Unexpected indexing error for document %s.", document_id)
            failed_doc = self._mark_document_failed(
                db,
                document_id,
                "An unexpected error occurred during document chunking or embedding.",
                extraction_method=extraction_result.extraction_method,
            )
            if failed_doc is None:
                raise DatabaseUnavailableError(
                    "Document indexing failed and status could not be updated."
                ) from None
            return failed_doc

        # Step 7: Mark document 'completed' only after both extraction and indexing succeed.
        try:
            doc = db.get(Document, document_id)
            if doc is None:
                raise DatabaseUnavailableError("Document disappeared during processing.")
            doc.status = DocumentStatus.COMPLETED.value
            doc.error_message = None
            doc.processed_at = datetime.now(UTC)
            db.commit()
            db.refresh(doc)
            logger.info(
                "Completed extraction and indexing for document %s "
                "(method=%s, units=%d, chunks=%d, needs_ocr=%s)",
                doc.id,
                extraction_result.extraction_method,
                len(page_rows),
                indexing_result.chunk_count,
                extraction_result.needs_ocr,
            )
            return doc
        except SQLAlchemyError as exc:
            logger.exception("Database failure finalizing document %s.", document_id)
            failed_doc = self._mark_document_failed(
                db,
                document_id,
                "Failed to finalize document completion status.",
                extraction_method=extraction_result.extraction_method,
            )
            if failed_doc is None:
                raise DatabaseUnavailableError("Failed to finalize document status.") from exc
            return failed_doc

    def reindex_document(self, db: Session, document_id: uuid.UUID) -> Document:
        """Idempotently re-chunk and re-embed an already-extracted document."""
        doc = self.get_document_status(db=db, document_id=document_id)
        previous_status = doc.status
        had_existing_chunks = doc.chunk_count > 0

        try:
            self.indexing_service.index_document(db=db, document_id=document_id)
        except IndexingError:
            # If the document had never completed before, reflect failed status;
            # if it already had valid chunks, preserve its previous state while
            # metadata_json["indexing"] records the failed re-index attempt.
            if not had_existing_chunks and previous_status != DocumentStatus.COMPLETED.value:
                self._mark_document_failed(
                    db,
                    document_id,
                    "Document re-indexing failed.",
                )
            raise

        try:
            refreshed = db.get(Document, document_id)
            if refreshed is None:
                raise NotFoundError(f"Document '{document_id}' was not found.")
            refreshed.status = DocumentStatus.COMPLETED.value
            refreshed.error_message = None
            refreshed.processed_at = datetime.now(UTC)
            db.commit()
            db.refresh(refreshed)
            return refreshed
        except SQLAlchemyError as exc:
            db.rollback()
            raise DatabaseUnavailableError(
                "Failed to update document status after re-index."
            ) from exc

    def list_documents(
        self,
        db: Session,
        *,
        page: int = 1,
        page_size: int = 20,
        status_filter: DocumentStatus | None = None,
    ) -> tuple[list[Document], int]:
        """Return paginated document summaries without loading extracted page text."""
        try:
            count_stmt = select(func.count()).select_from(Document)
            list_stmt = select(Document).order_by(Document.created_at.desc(), Document.id.desc())

            if status_filter is not None:
                count_stmt = count_stmt.where(Document.status == status_filter.value)
                list_stmt = list_stmt.where(Document.status == status_filter.value)

            total = int(db.execute(count_stmt).scalar_one())
            offset = (page - 1) * page_size
            items = list(db.execute(list_stmt.offset(offset).limit(page_size)).scalars().all())
            return items, total
        except SQLAlchemyError as exc:
            logger.exception("Database error while listing documents.")
            raise DatabaseUnavailableError("Failed to query documents.") from exc

    def get_document_detail(self, db: Session, document_id: uuid.UUID) -> Document:
        """Return a document with its ordered extracted pages or raise 404."""
        try:
            stmt = (
                select(Document)
                .options(selectinload(Document.pages))
                .where(Document.id == document_id)
            )
            doc = db.execute(stmt).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.exception("Database error while retrieving document %s.", document_id)
            raise DatabaseUnavailableError("Failed to retrieve document details.") from exc

        if doc is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")
        return doc

    def get_document_status(self, db: Session, document_id: uuid.UUID) -> Document:
        """Return lightweight document status metadata without loading page text."""
        try:
            doc = db.get(Document, document_id)
        except SQLAlchemyError as exc:
            logger.exception("Database error while retrieving status for %s.", document_id)
            raise DatabaseUnavailableError("Failed to retrieve document status.") from exc

        if doc is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")
        return doc

    def delete_document(self, db: Session, document_id: uuid.UUID) -> uuid.UUID:
        """Delete a document and its stored file using a recoverable two-phase strategy."""
        try:
            doc = db.get(Document, document_id)
        except SQLAlchemyError as exc:
            logger.exception("Database error while locating document %s for deletion.", document_id)
            raise DatabaseUnavailableError("Failed to look up document for deletion.") from exc

        if doc is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")

        # Phase 1: Stage stored file in .trash so it can be restored if DB commit fails.
        staged = self.storage_service.stage_delete(
            document_id=doc.id,
            relative_storage_path=doc.storage_path,
        )

        # Phase 2: Delete document row in PostgreSQL (cascades pages, chunks, and embeddings).
        try:
            db.delete(doc)
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            self.storage_service.restore_staged_delete(staged)
            logger.exception(
                "Database deletion failed for document %s; restored staged file.", document_id
            )
            raise DatabaseUnavailableError("Failed to delete document from database.") from exc

        # Phase 3: Permanently remove staged file after DB commit succeeds.
        self.storage_service.commit_staged_delete(staged)
        logger.info("Deleted document %s and cleaned up stored file.", document_id)
        return document_id
