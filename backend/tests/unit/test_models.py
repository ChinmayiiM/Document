"""Unit tests verifying ORM table definitions, constraints, and relationships."""

import app.models  # noqa: F401
from app.db.base import Base
from app.models import DocumentStatus, MessageRole, MessageStatus


def test_all_required_tables_registered_on_metadata() -> None:
    """Verify all required normalized tables are registered in SQLAlchemy metadata."""
    expected_tables = {
        "documents",
        "document_pages",
        "document_chunks",
        "chunk_embeddings",
        "conversations",
        "conversation_documents",
        "messages",
        "message_citations",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))


def test_cascade_delete_foreign_keys_configured() -> None:
    """Ensure child tables define ON DELETE CASCADE foreign keys appropriately."""
    pages_fks = list(Base.metadata.tables["document_pages"].foreign_keys)
    assert any(fk.column.table.name == "documents" and fk.ondelete == "CASCADE" for fk in pages_fks)

    chunks_fks = list(Base.metadata.tables["document_chunks"].foreign_keys)
    assert any(
        fk.column.table.name == "documents" and fk.ondelete == "CASCADE"
        for fk in chunks_fks
    )
    assert any(
        fk.column.table.name == "document_pages" and fk.ondelete == "SET NULL"
        for fk in chunks_fks
    )

    embeddings_fks = list(Base.metadata.tables["chunk_embeddings"].foreign_keys)
    assert any(
        fk.column.table.name == "document_chunks" and fk.ondelete == "CASCADE"
        for fk in embeddings_fks
    )

    messages_fks = list(Base.metadata.tables["messages"].foreign_keys)
    assert any(
        fk.column.table.name == "conversations" and fk.ondelete == "CASCADE"
        for fk in messages_fks
    )

    citations_fks = list(Base.metadata.tables["message_citations"].foreign_keys)
    assert {fk.column.table.name: fk.ondelete for fk in citations_fks} == {
        "messages": "CASCADE",
        "documents": "CASCADE",
        "document_chunks": "CASCADE",
    }


def test_status_and_role_enums() -> None:
    """Verify canonical status and role enum string values."""
    assert {s.value for s in DocumentStatus} == {"uploaded", "processing", "completed", "failed"}
    assert {r.value for r in MessageRole} == {"user", "assistant", "system"}
    assert {s.value for s in MessageStatus} == {"completed", "insufficient_evidence", "error"}
