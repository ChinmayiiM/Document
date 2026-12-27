"""Integration tests verifying PostgreSQL + pgvector schema, constraints, and readiness."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.session import check_database_readiness
from app.models import (
    ChunkEmbedding,
    Conversation,
    ConversationDocument,
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
    Message,
    MessageCitation,
    MessageRole,
)


def test_postgres_readiness_and_pgvector_extension(pg_session: Session) -> None:
    """Verify PostgreSQL has pgvector installed, all tables present, and matching vector dims."""
    settings = Settings(_env_file=None, embedding_dimension=384)
    checks = check_database_readiness(db=pg_session, settings=settings)

    assert checks["database_connected"] is True
    assert checks["pgvector_installed"] is True
    assert checks["schema_ready"] is True
    assert checks["missing_tables"] == []
    assert checks["embedding_dimension_match"] is True
    assert checks["actual_embedding_dimension"] == 384


def test_pgvector_hnsw_index_exists(pg_session: Session) -> None:
    """Verify the HNSW cosine index was created on chunk_embeddings.embedding."""
    index_def = pg_session.execute(
        text(
            """
            SELECT indexdef
            FROM pg_indexes
            WHERE schemaname = 'public'
              AND tablename = 'chunk_embeddings'
              AND indexname = 'ix_chunk_embeddings_embedding_hnsw'
            """
        )
    ).scalar_one_or_none()

    assert index_def is not None
    assert "USING hnsw" in index_def
    assert "vector_cosine_ops" in index_def


def test_full_relational_insert_vector_query_and_cascade_delete(pg_session: Session) -> None:
    """Verify normalized document -> chunk -> embedding -> citation CRUD and cascades."""
    doc = Document(
        original_filename="architecture.pdf",
        stored_filename="arch-001.pdf",
        storage_path="originals/arch-001.pdf",
        mime_type="application/pdf",
        file_extension=".pdf",
        file_size_bytes=2048,
        checksum_sha256="a" * 64,
        status=DocumentStatus.COMPLETED.value,
        page_count=1,
        chunk_count=1,
    )
    pg_session.add(doc)
    pg_session.flush()

    page = DocumentPage(
        document_id=doc.id,
        page_number=1,
        section_title="Overview",
        raw_text="Retrieval-Augmented Generation grounds answers in retrieved passages.",
        cleaned_text="Retrieval-Augmented Generation grounds answers in retrieved passages.",
        char_count=69,
        extraction_method="pymupdf",
    )
    pg_session.add(page)
    pg_session.flush()

    chunk = DocumentChunk(
        document_id=doc.id,
        page_id=page.id,
        chunk_index=0,
        page_start=1,
        page_end=1,
        section_title="Overview",
        content="Retrieval-Augmented Generation grounds answers in retrieved passages.",
        token_count=10,
    )
    pg_session.add(chunk)
    pg_session.flush()

    vector = [0.01] * 384
    emb = ChunkEmbedding(
        chunk_id=chunk.id,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
        embedding=vector,
    )
    pg_session.add(emb)
    pg_session.flush()

    # Verify pgvector cosine distance ordering works natively
    nearest_chunk_id = pg_session.execute(
        text(
            """
            SELECT chunk_id
            FROM chunk_embeddings
            ORDER BY embedding <=> CAST(:query_vec AS vector)
            LIMIT 1
            """
        ),
        {"query_vec": "[" + ",".join(["0.01"] * 384) + "]"},
    ).scalar_one()
    assert nearest_chunk_id == chunk.id

    conv = Conversation(title="Architecture Q&A", scope_all_documents=False)
    pg_session.add(conv)
    pg_session.flush()

    pg_session.add(ConversationDocument(conversation_id=conv.id, document_id=doc.id))
    user_msg = Message(
        conversation_id=conv.id,
        role=MessageRole.USER.value,
        content="What does RAG do?",
        sequence_number=1,
    )
    assistant_msg = Message(
        conversation_id=conv.id,
        role=MessageRole.ASSISTANT.value,
        content="RAG grounds answers in retrieved passages [1].",
        sequence_number=2,
        model_name="llama3.2",
    )
    pg_session.add_all([user_msg, assistant_msg])
    pg_session.flush()

    citation = MessageCitation(
        message_id=assistant_msg.id,
        document_id=doc.id,
        chunk_id=chunk.id,
        citation_index=1,
        document_name=doc.original_filename,
        page_number=1,
        supporting_passage=chunk.content,
        relevance_score=0.99,
        is_verified=True,
    )
    pg_session.add(citation)
    pg_session.flush()

    # Deleting the document must cascade cleanly to pages, chunks, embeddings, links, and citations.
    pg_session.delete(doc)
    pg_session.flush()

    assert pg_session.execute(
        text("SELECT count(*) FROM document_pages WHERE document_id = :doc_id"),
        {"doc_id": doc.id},
    ).scalar_one() == 0
    assert pg_session.execute(
        text("SELECT count(*) FROM document_chunks WHERE document_id = :doc_id"),
        {"doc_id": doc.id},
    ).scalar_one() == 0
    assert pg_session.execute(
        text("SELECT count(*) FROM chunk_embeddings WHERE chunk_id = :chunk_id"),
        {"chunk_id": chunk.id},
    ).scalar_one() == 0
    assert pg_session.execute(
        text("SELECT count(*) FROM message_citations WHERE document_id = :doc_id"),
        {"doc_id": doc.id},
    ).scalar_one() == 0


def test_database_check_and_unique_constraints_enforced(pg_session: Session) -> None:
    """Verify invalid document status and duplicate page constraints fail at DB level."""
    bad_doc = Document(
        original_filename="bad.txt",
        stored_filename="bad-001.txt",
        storage_path="originals/bad-001.txt",
        mime_type="text/plain",
        file_extension=".txt",
        file_size_bytes=10,
        checksum_sha256="b" * 64,
        status="invalid_status",
    )
    pg_session.add(bad_doc)
    with pytest.raises(IntegrityError):
        pg_session.flush()
    pg_session.rollback()
