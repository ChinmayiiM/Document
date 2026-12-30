"""Document indexing service coordinating chunking, embedding, and atomic persistence."""

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.exceptions import (
    ChunkingError,
    EmbeddingError,
    IndexingError,
    NotFoundError,
)
from app.models.document import ChunkEmbedding, Document, DocumentChunk, DocumentPage
from app.services.chunking.base import BaseChunkingStrategy, GeneratedChunk
from app.services.chunking.factory import get_chunking_strategy
from app.services.embedding.base import BaseEmbeddingProvider
from app.services.embedding.embedding_factory import get_embedding_provider

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IndexingResult:
    """Summary of a completed document chunking and embedding operation."""

    document_id: uuid.UUID
    chunk_count: int
    embedding_count: int
    embedding_model: str
    embedding_dimension: int
    status: str  # "indexed" | "skipped_no_text"
    indexed_at: datetime
    chunking_strategy: str = "token"


class DocumentIndexingService:
    """Coordinate configurable chunking, local embedding generation, and pgvector persistence.

    Replacement Safety & Idempotency:
    - All replacement chunks and validated embeddings are computed in memory FIRST.
    - Existing chunks/embeddings for a document are ONLY replaced inside a single
      atomic PostgreSQL transaction once replacement data is completely ready.
    - If chunking or embedding fails, previously valid chunks and embeddings remain
      untouched in PostgreSQL.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        chunking_service: BaseChunkingStrategy | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings
        self.chunking_service = chunking_service or get_chunking_strategy(settings)
        self.embedding_provider = embedding_provider or get_embedding_provider(settings)

    def _build_indexing_metadata(
        self,
        *,
        status: str,
        chunk_count: int,
        embedding_count: int,
        indexed_at: datetime,
    ) -> dict[str, Any]:
        """Build JSON-serializable indexing metadata recording exact strategy & config."""
        config = dict(self.chunking_service.strategy_config)
        meta: dict[str, Any] = {
            "status": status,
            "chunk_count": chunk_count,
            "embedding_count": embedding_count,
            "embedding_model": self.embedding_provider.model_name,
            "embedding_dimension": self.embedding_provider.expected_dimension,
            "chunking_strategy": self.chunking_service.strategy_name,
            "chunking_config": config,
            "indexed_at": indexed_at.isoformat(),
        }
        if "chunk_size_tokens" in config:
            meta["chunk_size_tokens"] = config["chunk_size_tokens"]
        if "chunk_overlap_tokens" in config:
            meta["chunk_overlap_tokens"] = config["chunk_overlap_tokens"]
        if "chunk_size_chars" in config:
            meta["chunk_size_chars"] = config["chunk_size_chars"]
        if "chunk_overlap_chars" in config:
            meta["chunk_overlap_chars"] = config["chunk_overlap_chars"]
        return meta

    def _record_indexing_failure(
        self,
        db: Session,
        document_id: uuid.UUID,
        reason: str,
    ) -> None:
        """Persist a safe indexing failure marker in metadata without losing prior chunks."""
        try:
            db.rollback()
            doc = db.get(Document, document_id)
            if doc is None:
                return
            meta = dict(doc.metadata_json or {})
            meta["indexing"] = {
                "status": "failed",
                "error_message": reason[:500],
                "embedding_model": self.embedding_provider.model_name,
                "embedding_dimension": self.embedding_provider.expected_dimension,
                "chunking_strategy": self.chunking_service.strategy_name,
                "attempted_at": datetime.now(UTC).isoformat(),
            }
            doc.metadata_json = meta
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            logger.error("Failed to record indexing failure metadata for document %s.", document_id)

    def index_document(self, db: Session, document_id: uuid.UUID) -> IndexingResult:
        """Chunk extracted pages, generate embeddings, and atomically persist to PostgreSQL."""
        try:
            stmt = (
                select(Document)
                .options(selectinload(Document.pages))
                .where(Document.id == document_id)
            )
            doc = db.execute(stmt).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.exception("Database error loading document %s for indexing.", document_id)
            raise IndexingError("Failed to load document for indexing.") from exc

        if doc is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")

        ordered_pages: list[DocumentPage] = sorted(doc.pages, key=lambda p: p.page_number)

        # Phase 1: Deterministic chunking in memory using the active strategy.
        try:
            generated_chunks: list[GeneratedChunk] = self.chunking_service.chunk_document_pages(
                ordered_pages
            )
        except ChunkingError as exc:
            self._record_indexing_failure(db, document_id, exc.message)
            raise IndexingError(exc.message) from exc
        except Exception as exc:
            logger.error("Unexpected chunking failure for document %s.", document_id)
            self._record_indexing_failure(db, document_id, "Document chunking failed.")
            raise IndexingError("Document chunking failed.") from exc

        now = datetime.now(UTC)

        # Handle documents with no extractable text (e.g. empty DOCX or image-only PDF needing OCR).
        if not generated_chunks:
            try:
                db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
                doc.chunk_count = 0
                meta = dict(doc.metadata_json or {})
                meta["indexing"] = self._build_indexing_metadata(
                    status="skipped_no_text",
                    chunk_count=0,
                    embedding_count=0,
                    indexed_at=now,
                )
                doc.metadata_json = meta
                db.commit()
                db.refresh(doc)
                logger.info("Document %s has no text to chunk; recorded 0 chunks.", doc.id)
                return IndexingResult(
                    document_id=doc.id,
                    chunk_count=0,
                    embedding_count=0,
                    embedding_model=self.embedding_provider.model_name,
                    embedding_dimension=self.embedding_provider.expected_dimension,
                    status="skipped_no_text",
                    indexed_at=now,
                    chunking_strategy=self.chunking_service.strategy_name,
                )
            except SQLAlchemyError as exc:
                db.rollback()
                logger.exception("Database error updating 0-chunk state for document %s.", doc.id)
                raise IndexingError("Failed to update empty document indexing state.") from exc

        # Phase 2: Generate and validate ALL replacement embeddings BEFORE mutating PostgreSQL.
        try:
            vectors = self.embedding_provider.embed_texts([c.content for c in generated_chunks])
        except EmbeddingError as exc:
            self._record_indexing_failure(db, document_id, exc.message)
            raise IndexingError(exc.message) from exc
        except Exception as exc:
            logger.error("Unexpected embedding failure for document %s.", document_id)
            self._record_indexing_failure(db, document_id, "Embedding generation failed.")
            raise IndexingError("Embedding generation failed.") from exc

        # Phase 3: Atomic PostgreSQL replacement (delete old -> insert new chunks + embeddings).
        try:
            db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
            db.flush()

            chunk_rows: list[DocumentChunk] = [
                DocumentChunk(
                    document_id=doc.id,
                    page_id=chunk.page_id,
                    chunk_index=chunk.chunk_index,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    source_page_number=chunk.source_page_number,
                    source_locator=chunk.source_locator,
                    section_title=chunk.section_title,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    metadata_json={
                        **dict(chunk.metadata),
                        "chunking_strategy": chunk.strategy_name,
                        "chunking_config": dict(self.chunking_service.strategy_config),
                    },
                )
                for chunk in generated_chunks
            ]
            db.add_all(chunk_rows)
            db.flush()

            embedding_rows: list[ChunkEmbedding] = [
                ChunkEmbedding(
                    chunk_id=chunk_row.id,
                    model_name=self.embedding_provider.model_name,
                    dimensions=self.embedding_provider.expected_dimension,
                    embedding=vector,
                )
                for chunk_row, vector in zip(chunk_rows, vectors, strict=True)
            ]
            db.add_all(embedding_rows)

            doc.chunk_count = len(chunk_rows)
            meta = dict(doc.metadata_json or {})
            meta["indexing"] = self._build_indexing_metadata(
                status="indexed",
                chunk_count=len(chunk_rows),
                embedding_count=len(embedding_rows),
                indexed_at=now,
            )
            doc.metadata_json = meta

            db.commit()
            db.refresh(doc)

            logger.info(
                "Indexed document %s (strategy=%s, chunks=%d, embeddings=%d, model=%s, dim=%d).",
                doc.id,
                self.chunking_service.strategy_name,
                len(chunk_rows),
                len(embedding_rows),
                self.embedding_provider.model_name,
                self.embedding_provider.expected_dimension,
            )

            return IndexingResult(
                document_id=doc.id,
                chunk_count=len(chunk_rows),
                embedding_count=len(embedding_rows),
                embedding_model=self.embedding_provider.model_name,
                embedding_dimension=self.embedding_provider.expected_dimension,
                status="indexed",
                indexed_at=now,
                chunking_strategy=self.chunking_service.strategy_name,
            )
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database failure persisting chunks/embeddings for %s.", doc.id)
            self._record_indexing_failure(
                db,
                document_id,
                "Failed to persist document chunks and embeddings to PostgreSQL.",
            )
            raise IndexingError(
                "Failed to persist document chunks and embeddings to PostgreSQL."
            ) from exc
