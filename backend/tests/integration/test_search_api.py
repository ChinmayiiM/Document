"""PostgreSQL + pgvector integration tests for Phase 4 semantic search and retrieval."""

import math
import uuid
from collections.abc import Sequence
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.routes.search import get_retrieval_service
from app.core.config import Settings
from app.db.session import get_db
from app.main import create_app
from app.models.document import (
    ChunkEmbedding,
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
)
from app.services.embedding.base import BaseEmbeddingProvider
from app.services.retrieval.retrieval_service import RetrievalService


class ControlledSemanticEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic 384-d provider mapping topic keywords to controlled unit vectors.

    Using explicit basis axes gives exact, predictable cosine similarity scores inside
    PostgreSQL pgvector without requiring model downloads during fast integration tests:
      - axis 0: billing / refund / invoice
      - axis 1: security / encryption / compliance
      - axis 2: deployment / docker / kubernetes
      - axis 3: fallback / unrelated
    """

    def __init__(self, *, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.expected_dimension = 384
        self.batch_size = 32
        self.normalize_embeddings = True

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for raw in texts:
            lower = raw.lower()
            vec = [0.0] * self.expected_dimension

            if any(k in lower for k in ("refund", "billing", "invoice")):
                vec[0] += 1.0
            if "partial" in lower or "30-day" in lower:
                vec[0] += 0.8
                vec[1] += 0.2
            if any(k in lower for k in ("encryption", "security", "tls", "compliance")):
                vec[1] += 1.0
            if any(k in lower for k in ("docker", "kubernetes", "deployment", "container")):
                vec[2] += 1.0

            if not any(vec):
                vec[3] = 1.0

            norm = math.sqrt(sum(v * v for v in vec))
            vectors.append([v / norm for v in vec])
        return vectors


def _seed_indexed_document(
    session: Session,
    provider: BaseEmbeddingProvider,
    *,
    filename: str,
    ext: str,
    status: str = DocumentStatus.COMPLETED.value,
    chunks_spec: list[tuple[int | None, str, str | None, str]],
) -> Document:
    """Create a document with pages, chunks, and 384-d pgvector embeddings in PostgreSQL."""
    doc_id = uuid.uuid4()
    mime_map = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".txt": "text/plain",
    }
    doc = Document(
        id=doc_id,
        original_filename=filename,
        stored_filename=f"{doc_id}{ext}",
        storage_path=f"originals/{doc_id}/{doc_id}{ext}",
        mime_type=mime_map.get(ext, "text/plain"),
        file_extension=ext,
        file_size_bytes=1024,
        checksum_sha256=uuid.uuid4().hex + uuid.uuid4().hex,
        status=status,
        page_count=len(chunks_spec) if ext == ".pdf" else None,
        chunk_count=len(chunks_spec),
        metadata_json={},
    )
    session.add(doc)
    session.flush()

    vectors = provider.embed_texts([item[3] for item in chunks_spec])

    for idx, ((source_page_num, locator, section_title, content), vector) in enumerate(
        zip(chunks_spec, vectors, strict=True)
    ):
        page = DocumentPage(
            document_id=doc.id,
            page_number=idx + 1,
            source_page_number=source_page_num,
            source_locator=locator,
            section_title=section_title,
            raw_text=content,
            cleaned_text=content,
            char_count=len(content),
            extraction_method="pymupdf" if ext == ".pdf" else "python-docx",
        )
        session.add(page)
        session.flush()

        chunk = DocumentChunk(
            document_id=doc.id,
            page_id=page.id,
            chunk_index=idx,
            content=content,
            token_count=max(1, len(content.split())),
            page_start=source_page_num,
            page_end=source_page_num,
            source_page_number=source_page_num,
            source_locator=locator,
            section_title=section_title,
            char_start=0,
            char_end=len(content),
            metadata_json={"source_type": ext.lstrip(".")},
        )
        session.add(chunk)
        session.flush()

        session.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                model_name=provider.model_name,
                dimensions=provider.expected_dimension,
                embedding=vector,
            )
        )

    session.flush()
    return doc


def _build_search_client(
    pg_session: Session,
    provider: BaseEmbeddingProvider,
    settings: Settings | None = None,
) -> TestClient:
    """Create a FastAPI TestClient wired to the transactional PostgreSQL session."""
    effective_settings = settings or Settings(_env_file=None, retrieval_min_score=0.0)
    app = create_app(settings=effective_settings)
    retrieval_service = RetrievalService(settings=effective_settings, embedding_provider=provider)

    def _override_db():
        yield pg_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval_service
    return TestClient(app, raise_server_exceptions=False)


def test_semantic_search_ranking_top_k_and_threshold(pg_session: Session) -> None:
    """Returns relevant chunks ordered by highest similarity, honoring top_k and min_similarity."""
    provider = ControlledSemanticEmbeddingProvider()
    pdf_doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="billing_policy.pdf",
        ext=".pdf",
        chunks_spec=[
            (1, "page:1", None, "Full refund and billing policy for annual invoices."),
            (2, "page:2", None, "Partial 30-day refund policy with security review."),
            (3, "page:3", None, "Docker container deployment guide for production."),
        ],
    )

    client = _build_search_client(pg_session, provider)

    # Search scoped to this doc with min_similarity=0.5 -> excludes orthogonal Docker chunk
    resp = client.post(
        "/api/v1/search",
        json={
            "query": "refund billing invoice",
            "top_k": 5,
            "min_similarity": 0.5,
            "document_ids": [str(pdf_doc.id)],
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["total_results"] == 2
    assert body["results"][0]["source_page_number"] == 1
    assert body["results"][0]["source_locator"] == "page:1"
    assert body["results"][0]["similarity"] == pytest.approx(1.0, abs=1e-4)
    assert body["results"][1]["source_page_number"] == 2
    assert body["results"][0]["similarity"] > body["results"][1]["similarity"]

    # Enforce top_k=1
    resp_top1 = client.post(
        "/api/v1/search",
        json={
            "query": "refund billing invoice",
            "top_k": 1,
            "min_similarity": 0.0,
            "document_ids": [str(pdf_doc.id)],
        },
    )
    assert resp_top1.status_code == 200
    assert resp_top1.json()["total_results"] == 1
    assert resp_top1.json()["results"][0]["chunk_index"] == 0


def test_document_scoped_vs_all_documents_and_metadata_preservation(pg_session: Session) -> None:
    """Verifies document_ids scoping, unscoped multi-doc search, and PDF/DOCX/TXT metadata."""
    provider = ControlledSemanticEmbeddingProvider()
    pdf_doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="security_whitepaper.pdf",
        ext=".pdf",
        chunks_spec=[
            (4, "page:4", "Encryption", "TLS 1.3 encryption protects data in transit."),
        ],
    )
    docx_doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="compliance_guide.docx",
        ext=".docx",
        chunks_spec=[
            (
                None,
                "section:1:paragraphs:0-2",
                "Compliance Controls",
                "Security compliance requires annual audits.",
            ),
        ],
    )
    txt_doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="ops_notes.txt",
        ext=".txt",
        chunks_spec=[
            (None, "lines:1-12", None, "Security monitoring runs continuously."),
        ],
    )

    client = _build_search_client(pg_session, provider)

    # Scoped to DOCX only -> excludes PDF and TXT
    scoped = client.post(
        "/api/v1/search",
        json={
            "query": "security encryption compliance",
            "top_k": 5,
            "min_similarity": 0.5,
            "document_ids": [str(docx_doc.id), str(docx_doc.id)],  # duplicate ID deduplicated
        },
    )
    assert scoped.status_code == 200
    scoped_body = scoped.json()
    assert scoped_body["total_results"] == 1
    hit = scoped_body["results"][0]
    assert hit["document_id"] == str(docx_doc.id)
    assert hit["filename"] == "compliance_guide.docx"
    assert hit["source_page_number"] is None
    assert hit["source_locator"] == "section:1:paragraphs:0-2"
    assert hit["section_title"] == "Compliance Controls"

    # Unscoped search across all eligible completed documents (includes PDF, DOCX, TXT)
    unscoped = client.post(
        "/api/v1/search",
        json={
            "query": "security encryption compliance",
            "top_k": 10,
            "min_similarity": 0.5,
        },
    )
    assert unscoped.status_code == 200
    hits = unscoped.json()["results"]
    returned_doc_ids = {item["document_id"] for item in hits}
    assert {str(pdf_doc.id), str(docx_doc.id), str(txt_doc.id)}.issubset(returned_doc_ids)

    # No duplicate chunk IDs
    chunk_ids = [item["chunk_id"] for item in hits]
    assert len(chunk_ids) == len(set(chunk_ids))

    # Verify PDF has 1-based page number while TXT has null page number + lines locator
    pdf_hit = next(item for item in hits if item["document_id"] == str(pdf_doc.id))
    assert pdf_hit["source_page_number"] == 4
    assert pdf_hit["source_locator"] == "page:4"

    txt_hit = next(item for item in hits if item["document_id"] == str(txt_doc.id))
    assert txt_hit["source_page_number"] is None
    assert txt_hit["source_locator"] == "lines:1-12"

    # Verify persisted DB rows preserve PDF page ranges and NULL page_start/page_end for DOCX/TXT
    pdf_db_chunk = pg_session.query(DocumentChunk).filter_by(document_id=pdf_doc.id).one()
    assert pdf_db_chunk.page_start == 4
    assert pdf_db_chunk.page_end == 4

    docx_db_chunk = pg_session.query(DocumentChunk).filter_by(document_id=docx_doc.id).one()
    assert docx_db_chunk.page_start is None
    assert docx_db_chunk.page_end is None

    txt_db_chunk = pg_session.query(DocumentChunk).filter_by(document_id=txt_doc.id).one()
    assert txt_db_chunk.page_start is None
    assert txt_db_chunk.page_end is None


def test_excludes_failed_processing_and_deleted_documents(pg_session: Session) -> None:
    """Failed, processing, and deleted documents are never returned in search results."""
    provider = ControlledSemanticEmbeddingProvider()
    completed_doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="active.pdf",
        ext=".pdf",
        status=DocumentStatus.COMPLETED.value,
        chunks_spec=[(1, "page:1", None, "Kubernetes deployment best practices.")],
    )
    failed_doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="broken.pdf",
        ext=".pdf",
        status=DocumentStatus.FAILED.value,
        chunks_spec=[(1, "page:1", None, "Kubernetes deployment failure trace.")],
    )
    processing_doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="pending.pdf",
        ext=".pdf",
        status=DocumentStatus.PROCESSING.value,
        chunks_spec=[(1, "page:1", None, "Kubernetes deployment still indexing.")],
    )

    client = _build_search_client(pg_session, provider)

    resp = client.post(
        "/api/v1/search",
        json={
            "query": "kubernetes deployment",
            "top_k": 10,
            "min_similarity": 0.5,
            "document_ids": [str(completed_doc.id), str(failed_doc.id), str(processing_doc.id)],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 1
    assert body["results"][0]["document_id"] == str(completed_doc.id)

    # Delete completed_doc and verify it disappears from search
    pg_session.delete(completed_doc)
    pg_session.flush()

    after_delete = client.post(
        "/api/v1/search",
        json={
            "query": "kubernetes deployment",
            "top_k": 10,
            "min_similarity": 0.5,
            "document_ids": [str(failed_doc.id)],
        },
    )
    assert after_delete.status_code == 200
    assert after_delete.json()["total_results"] == 0
    assert after_delete.json()["results"] == []


def test_nonexistent_document_id_and_invalid_uuid_handling(pg_session: Session) -> None:
    """Nonexistent document IDs return 404; malformed UUIDs return 422."""
    provider = ControlledSemanticEmbeddingProvider()
    client = _build_search_client(pg_session, provider)

    missing_id = str(uuid.uuid4())
    resp_404 = client.post(
        "/api/v1/search",
        json={"query": "refund policy", "document_ids": [missing_id]},
    )
    assert resp_404.status_code == 404
    err = resp_404.json()
    assert err["error_code"] == "not_found"
    assert missing_id in err["details"]["missing_document_ids"]

    resp_422 = client.post(
        "/api/v1/search",
        json={"query": "refund policy", "document_ids": ["not-a-valid-uuid"]},
    )
    assert resp_422.status_code == 422


def test_neighboring_chunk_context_expansion(pg_session: Session) -> None:
    """include_neighbors=True attaches adjacent chunks within configured window."""
    provider = ControlledSemanticEmbeddingProvider()
    doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="manual.pdf",
        ext=".pdf",
        chunks_spec=[
            (1, "page:1", None, "General introduction to the manual."),
            (2, "page:2", None, "Refund and billing escalation procedure."),
            (3, "page:3", None, "Appendix with support hours."),
            (4, "page:4", None, "Unrelated copyright notice."),
        ],
    )

    settings = Settings(_env_file=None, retrieval_min_score=0.5, retrieval_neighbor_window=1)
    client = _build_search_client(pg_session, provider, settings=settings)

    resp = client.post(
        "/api/v1/search",
        json={
            "query": "refund billing",
            "top_k": 1,
            "min_similarity": 0.5,
            "document_ids": [str(doc.id)],
            "include_neighbors": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 1
    hit = body["results"][0]
    assert hit["chunk_index"] == 1
    neighbor_indices = [n["chunk_index"] for n in hit["neighbors"]]
    assert neighbor_indices == [0, 2]


def test_search_database_failure_returns_sanitized_503(pg_session: Session) -> None:
    """Database errors during vector search return sanitized HTTP 503."""
    provider = ControlledSemanticEmbeddingProvider()
    client = _build_search_client(pg_session, provider)

    with patch.object(pg_session, "execute", side_effect=SQLAlchemyError("db connection lost")):
        resp = client.post("/api/v1/search", json={"query": "refund policy"})

    assert resp.status_code == 503
    assert resp.json()["error_code"] == "database_unavailable"


def test_explain_search_query_returns_postgresql_plan(pg_session: Session) -> None:
    """Verifies real PostgreSQL EXPLAIN runs cleanly with bound vector and document_id params."""
    provider = ControlledSemanticEmbeddingProvider()
    doc = _seed_indexed_document(
        pg_session,
        provider,
        filename="plan_check.pdf",
        ext=".pdf",
        chunks_spec=[(1, "page:1", None, "Refund billing terms for plan verification.")],
    )
    settings = Settings(_env_file=None)
    service = RetrievalService(settings=settings, embedding_provider=provider)
    query_vec = provider.embed_texts(["refund billing"])[0]

    unscoped_plan = service.explain_search_query(
        pg_session,
        query_vector=query_vec,
        top_k=5,
        min_similarity=0.2,
    )
    assert len(unscoped_plan) > 0
    assert any("Limit" in line or "Scan" in line for line in unscoped_plan)

    scoped_plan = service.explain_search_query(
        pg_session,
        query_vector=query_vec,
        top_k=5,
        min_similarity=0.2,
        scoped_document_ids=[doc.id],
    )
    assert len(scoped_plan) > 0
    assert any("Limit" in line or "Scan" in line for line in scoped_plan)


def test_empty_database_returns_empty_results(pg_session: Session) -> None:
    """Searching an empty database returns HTTP 200 with an empty results list."""
    pg_session.query(Document).delete()
    pg_session.flush()

    provider = ControlledSemanticEmbeddingProvider()
    client = _build_search_client(pg_session, provider)

    resp = client.post(
        "/api/v1/search",
        json={"query": "refund billing policy", "top_k": 5, "min_similarity": 0.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"] == []
    assert body["total_results"] == 0
