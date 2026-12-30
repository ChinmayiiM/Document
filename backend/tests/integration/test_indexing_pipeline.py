"""PostgreSQL + pgvector integration tests for Phase 3 chunking, embedding, and indexing."""

import hashlib
import math
import uuid
from collections.abc import Sequence
from unittest.mock import patch

import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import EmbeddingError, IndexingError
from app.models.document import (
    ChunkEmbedding,
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
)
from app.services.chunking.chunking_service import ChunkingService
from app.services.embedding.base import BaseEmbeddingProvider
from app.services.indexing_service import DocumentIndexingService
from tests.unit.test_chunking_service import DeterministicWordTokenizer


class DeterministicMockEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic normalized 384-d embedding provider for fast PostgreSQL integration tests."""

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension: int = 384,
        should_fail: bool = False,
    ) -> None:
        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self.batch_size = 32
        self.normalize_embeddings = True
        self.should_fail = should_fail

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if self.should_fail:
            raise EmbeddingError("Simulated embedding provider failure.")
        vectors: list[list[float]] = []
        for item in texts:
            digest = hashlib.sha256(item.encode("utf-8")).digest()
            raw = [
                ((digest[i % len(digest)] / 255.0) - 0.5)
                for i in range(self.expected_dimension)
            ]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vectors.append([x / norm for x in raw])
        return vectors


def _create_sample_document_with_pages(
    session: Session,
    *,
    ext: str = ".pdf",
    pages_spec: list[tuple[int, int | None, str, str | None, str]],
) -> Document:
    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        original_filename=f"sample{ext}",
        stored_filename=f"{doc_id}{ext}",
        storage_path=f"originals/{doc_id}/{doc_id}{ext}",
        mime_type="application/pdf" if ext == ".pdf" else "text/plain",
        file_extension=ext,
        file_size_bytes=512,
        checksum_sha256="c" * 64,
        status=DocumentStatus.PROCESSING.value,
        page_count=len(pages_spec) if ext == ".pdf" else None,
        chunk_count=0,
        metadata_json={},
    )
    session.add(doc)
    session.flush()

    for page_num, source_page_num, locator, section_title, content in pages_spec:
        session.add(
            DocumentPage(
                document_id=doc.id,
                page_number=page_num,
                source_page_number=source_page_num,
                source_locator=locator,
                section_title=section_title,
                raw_text=content,
                cleaned_text=content,
                char_count=len(content),
                extraction_method="pymupdf" if ext == ".pdf" else "python-docx",
            )
        )
    session.flush()
    return doc


def test_indexing_persists_chunks_embeddings_and_source_metadata(pg_session: Session) -> None:
    """Persists chunks and 384-d pgvector embeddings with exact PDF/DOCX source metadata."""
    settings = Settings(_env_file=None, chunk_size_tokens=12, chunk_overlap_tokens=3)
    chunker = ChunkingService(
        tokenizer=DeterministicWordTokenizer(),
        chunk_size_tokens=12,
        chunk_overlap_tokens=3,
    )
    provider = DeterministicMockEmbeddingProvider(expected_dimension=384)
    indexing_service = DocumentIndexingService(
        settings=settings,
        chunking_service=chunker,
        embedding_provider=provider,
    )

    page1_text = " ".join(f"alpha{i}" for i in range(18))
    page2_text = "Second page short summary."
    doc = _create_sample_document_with_pages(
        pg_session,
        ext=".pdf",
        pages_spec=[
            (1, 1, "page:1", None, page1_text),
            (2, 2, "page:2", None, page2_text),
        ],
    )

    result = indexing_service.index_document(pg_session, doc.id)

    assert result.status == "indexed"
    assert result.chunk_count >= 3
    assert result.embedding_count == result.chunk_count
    assert result.embedding_dimension == 384

    persisted_chunks = (
        pg_session.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    assert len(persisted_chunks) == result.chunk_count
    assert persisted_chunks[0].source_page_number == 1
    assert persisted_chunks[0].source_locator == "page:1"
    assert persisted_chunks[-1].source_page_number == 2
    assert persisted_chunks[-1].source_locator == "page:2"

    persisted_embeddings = (
        pg_session.query(ChunkEmbedding)
        .join(DocumentChunk, ChunkEmbedding.chunk_id == DocumentChunk.id)
        .filter(DocumentChunk.document_id == doc.id)
        .all()
    )
    assert len(persisted_embeddings) == result.chunk_count
    assert all(e.dimensions == 384 for e in persisted_embeddings)
    assert all(
        e.model_name == "sentence-transformers/all-MiniLM-L6-v2" for e in persisted_embeddings
    )

    # Verify pgvector stored actual 384-d vector in PostgreSQL
    pg_dim = pg_session.execute(
        text(
            """
            SELECT vector_dims(ce.embedding)
            FROM chunk_embeddings ce
            JOIN document_chunks dc ON dc.id = ce.chunk_id
            WHERE dc.document_id = :doc_id
            LIMIT 1
            """
        ),
        {"doc_id": doc.id},
    ).scalar_one()
    assert pg_dim == 384


def test_reindexing_is_idempotent_and_failure_preserves_prior_embeddings(
    pg_session: Session,
) -> None:
    """Re-indexing creates zero duplicates and a failed re-index preserves prior valid chunks."""
    settings = Settings(_env_file=None, chunk_size_tokens=20, chunk_overlap_tokens=4)
    chunker = ChunkingService(
        tokenizer=DeterministicWordTokenizer(),
        chunk_size_tokens=20,
        chunk_overlap_tokens=4,
    )
    provider = DeterministicMockEmbeddingProvider(expected_dimension=384)
    indexing_service = DocumentIndexingService(
        settings=settings,
        chunking_service=chunker,
        embedding_provider=provider,
    )

    doc = _create_sample_document_with_pages(
        pg_session,
        ext=".docx",
        pages_spec=[
            (
                1,
                None,
                "section:1:paragraphs:0-2",
                "Overview",
                "DOCX section content for idempotency test.",
            ),
        ],
    )

    first = indexing_service.index_document(pg_session, doc.id)
    second = indexing_service.index_document(pg_session, doc.id)

    assert first.chunk_count == second.chunk_count == 1
    chunk_rows = (
        pg_session.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).all()
    )
    assert len(chunk_rows) == 1
    assert chunk_rows[0].source_page_number is None
    assert chunk_rows[0].source_locator == "section:1:paragraphs:0-2"

    # Simulate embedding failure during re-index: prior valid chunks/embeddings must remain.
    provider.should_fail = True
    with pytest.raises(IndexingError):
        indexing_service.index_document(pg_session, doc.id)

    remaining_chunks = (
        pg_session.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).count()
    )
    remaining_embeddings = (
        pg_session.query(ChunkEmbedding)
        .join(DocumentChunk, ChunkEmbedding.chunk_id == DocumentChunk.id)
        .filter(DocumentChunk.document_id == doc.id)
        .count()
    )
    assert remaining_chunks == 1
    assert remaining_embeddings == 1

    # Deleting the document must cascade cleanly to chunks and embeddings
    pg_session.delete(doc)
    pg_session.flush()
    assert pg_session.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).count() == 0
    assert (
        pg_session.query(ChunkEmbedding)
        .join(DocumentChunk, ChunkEmbedding.chunk_id == DocumentChunk.id)
        .filter(DocumentChunk.document_id == doc.id)
        .count()
        == 0
    )


def test_db_persistence_failure_rolls_back_and_preserves_prior_chunks(
    pg_session: Session,
) -> None:
    """A DB error after deleting old chunks rolls back atomically with zero data loss."""
    settings = Settings(_env_file=None, chunk_size_tokens=20, chunk_overlap_tokens=4)
    chunker = ChunkingService(
        tokenizer=DeterministicWordTokenizer(),
        chunk_size_tokens=20,
        chunk_overlap_tokens=4,
    )
    provider = DeterministicMockEmbeddingProvider(expected_dimension=384)
    indexing_service = DocumentIndexingService(
        settings=settings,
        chunking_service=chunker,
        embedding_provider=provider,
    )

    doc = _create_sample_document_with_pages(
        pg_session,
        ext=".txt",
        pages_spec=[(1, None, "lines:1-2", None, "Line one.\nLine two.")],
    )
    first = indexing_service.index_document(pg_session, doc.id)
    assert first.chunk_count == 1
    original_chunk_id = (
        pg_session.query(DocumentChunk.id)
        .filter(DocumentChunk.document_id == doc.id)
        .scalar()
    )

    # Simulate DB commit failure during re-indexing AFTER old chunks were deleted in tx.
    real_commit = pg_session.commit
    calls = {"count": 0}

    def _fail_first_commit() -> None:
        calls["count"] += 1
        if calls["count"] == 1:
            raise SQLAlchemyError("disk full")
        real_commit()

    with (
        patch.object(pg_session, "commit", side_effect=_fail_first_commit),
        pytest.raises(IndexingError, match="persist document chunks"),
    ):
        indexing_service.index_document(pg_session, doc.id)

    pg_session.expire_all()
    persisted_chunks = (
        pg_session.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).all()
    )
    assert len(persisted_chunks) == 1
    assert persisted_chunks[0].id == original_chunk_id
    assert (
        pg_session.query(ChunkEmbedding)
        .join(DocumentChunk, ChunkEmbedding.chunk_id == DocumentChunk.id)
        .filter(DocumentChunk.document_id == doc.id)
        .count()
        == 1
    )
    refreshed_doc = pg_session.get(Document, doc.id)
    assert refreshed_doc is not None
    assert refreshed_doc.chunk_count == 1
    assert refreshed_doc.metadata_json["indexing"]["status"] == "failed"


def test_indexing_supports_recursive_character_and_avoids_mixing_strategies(
    pg_session: Session,
) -> None:
    """Both strategies index end-to-end with 384-d embeddings and never mix chunks."""
    from app.services.chunking.factory import get_chunking_strategy

    provider = DeterministicMockEmbeddingProvider(expected_dimension=384)
    doc = _create_sample_document_with_pages(
        pg_session,
        ext=".pdf",
        pages_spec=[
            (
                1,
                1,
                "page:1",
                "Intro",
                "Paragraph one explains grounded citations in healthcare analytics.\n\n"
                "Paragraph two describes strict validation rules for retrieved chunks.",
            ),
            (
                2,
                2,
                "page:2",
                "Details",
                "Second page keeps its own page boundary and source locator intact.",
            ),
        ],
    )

    # First run with recursive_character strategy
    rec_settings = Settings(
        _env_file=None,
        chunking_strategy="recursive_character",
        recursive_chunk_size_chars=80,
        recursive_chunk_overlap_chars=15,
    )
    rec_indexer = DocumentIndexingService(
        settings=rec_settings,
        chunking_service=get_chunking_strategy(rec_settings),
        embedding_provider=provider,
    )
    rec_result = rec_indexer.index_document(pg_session, doc.id)

    assert rec_result.status == "indexed"
    assert rec_result.chunking_strategy == "recursive_character"
    assert rec_result.chunk_count >= 3
    assert rec_result.embedding_count == rec_result.chunk_count

    rec_chunks = (
        pg_session.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    assert all(c.metadata_json["chunking_strategy"] == "recursive_character" for c in rec_chunks)
    assert all(c.metadata_json["chunking_config"]["chunk_size_chars"] == 80 for c in rec_chunks)
    assert rec_chunks[0].source_page_number == 1
    assert rec_chunks[0].source_locator == "page:1"
    assert rec_chunks[-1].source_page_number == 2
    assert rec_chunks[-1].source_locator == "page:2"

    # Re-index with token strategy: must atomically replace ALL chunks (zero mixed strategies)
    tok_settings = Settings(
        _env_file=None,
        chunking_strategy="token",
        chunk_size_tokens=20,
        chunk_overlap_tokens=4,
    )
    tok_indexer = DocumentIndexingService(
        settings=tok_settings,
        chunking_service=get_chunking_strategy(
            tok_settings,
            tokenizer=DeterministicWordTokenizer(),
        ),
        embedding_provider=provider,
    )
    tok_result = tok_indexer.index_document(pg_session, doc.id)
    assert tok_result.chunking_strategy == "token"

    tok_chunks = (
        pg_session.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    assert len(tok_chunks) == tok_result.chunk_count
    assert all(c.metadata_json["chunking_strategy"] == "token" for c in tok_chunks)
    refreshed_doc = pg_session.get(Document, doc.id)
    assert refreshed_doc is not None
    assert refreshed_doc.metadata_json["indexing"]["chunking_strategy"] == "token"
    assert refreshed_doc.metadata_json["indexing"]["chunk_size_tokens"] == 20
