"""Integration tests for Phase 2 document upload, extraction, persistence, and CRUD APIs."""

import io
import uuid
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.api.routes.documents import get_document_service
from app.core.config import Settings
from app.core.exceptions import IndexingError
from app.main import create_app
from app.services.chunking.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.indexing_service import DocumentIndexingService
from tests.integration.test_indexing_pipeline import DeterministicMockEmbeddingProvider
from tests.unit.test_chunking_service import DeterministicWordTokenizer


def _build_pdf(pages: list[str], *, encrypted: bool = False) -> bytes:
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        if page_text:
            page.insert_text((72, 72), page_text)
    if encrypted:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="secret",
            owner_pw="owner",
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def _build_docx() -> bytes:
    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_heading("Section Alpha", level=1)
    doc.add_paragraph("Alpha paragraph text.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Key"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Region"
    table.cell(1, 1).text = "APAC"
    doc.add_heading("Section Beta", level=1)
    doc.add_paragraph("Beta paragraph text.")
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def live_doc_client(
    pg_engine: Engine,
    tmp_path: Path,
) -> Generator[tuple[TestClient, Path, list[uuid.UUID]], None, None]:
    """Create a FastAPI TestClient backed by live PostgreSQL and temporary storage."""
    storage_dir = tmp_path / "storage"
    settings = Settings(
        _env_file=None,
        app_env="test",
        storage_dir=str(storage_dir),
        database_url=pg_engine.url.render_as_string(hide_password=False),
        max_upload_size_mb=2,
    )
    app = create_app(settings=settings)
    mock_indexing = DocumentIndexingService(
        settings=settings,
        chunking_service=ChunkingService(
            tokenizer=DeterministicWordTokenizer(),
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        ),
        embedding_provider=DeterministicMockEmbeddingProvider(
            model_name=settings.embedding_model,
            expected_dimension=settings.embedding_dimension,
        ),
    )
    app.dependency_overrides[get_document_service] = lambda: DocumentService(
        settings=settings,
        indexing_service=mock_indexing,
    )
    created_ids: list[uuid.UUID] = []

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, storage_dir, created_ids

    # Clean up any test documents created during this test
    if created_ids:
        with pg_engine.begin() as conn:
            for doc_id in created_ids:
                conn.execute(text("DELETE FROM documents WHERE id = :id"), {"id": doc_id})


def test_upload_extract_persist_and_retrieve_pdf_docx_txt(
    live_doc_client: tuple[TestClient, Path, list[uuid.UUID]],
    pg_engine: Engine,
) -> None:
    """End-to-end upload, extraction, DB persistence, detail, and status for all 3 formats."""
    client, storage_dir, created_ids = live_doc_client

    # 1. PDF upload
    pdf_bytes = _build_pdf(["First PDF page content.", "Second PDF page content."])
    pdf_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("quarterly_report.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_resp.status_code == 201, pdf_resp.text
    pdf_data = pdf_resp.json()
    pdf_id = uuid.UUID(pdf_data["id"])
    created_ids.append(pdf_id)

    assert pdf_data["original_filename"] == "quarterly_report.pdf"
    assert pdf_data["file_type"] == "pdf"
    assert pdf_data["status"] == "completed"
    assert pdf_data["page_count"] == 2
    assert pdf_data["chunk_count"] == 2
    assert pdf_data["indexing_status"] == "indexed"
    assert pdf_data["extraction_method"] == "pymupdf"

    # Verify stored file exists on disk under document UUID directory
    stored_pdf = storage_dir / "originals" / str(pdf_id) / f"{pdf_id}.pdf"
    assert stored_pdf.exists()

    # Verify detail API returns persisted pages in order
    detail_resp = client.get(f"/api/v1/documents/{pdf_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert len(detail["pages"]) == 2
    assert [p["source_page_number"] for p in detail["pages"]] == [1, 2]
    assert [p["source_locator"] for p in detail["pages"]] == ["page:1", "page:2"]
    assert "First PDF page content." in detail["pages"][0]["cleaned_text"]
    assert "Second PDF page content." in detail["pages"][1]["cleaned_text"]

    # 2. DOCX upload
    docx_resp = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "handbook.docx",
                _build_docx(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_resp.status_code == 201, docx_resp.text
    docx_data = docx_resp.json()
    docx_id = uuid.UUID(docx_data["id"])
    created_ids.append(docx_id)

    assert docx_data["file_type"] == "docx"
    assert docx_data["status"] == "completed"
    assert docx_data["page_count"] is None

    docx_detail = client.get(f"/api/v1/documents/{docx_id}").json()
    assert len(docx_detail["pages"]) == 2
    assert docx_detail["pages"][0]["source_page_number"] is None
    assert docx_detail["pages"][0]["section_title"] == "Section Alpha"
    assert "Region | APAC" in docx_detail["pages"][0]["cleaned_text"]

    # 3. TXT upload
    txt_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"Line 1\nLine 2\nLine 3", "text/plain")},
    )
    assert txt_resp.status_code == 201, txt_resp.text
    txt_data = txt_resp.json()
    txt_id = uuid.UUID(txt_data["id"])
    created_ids.append(txt_id)

    assert txt_data["file_type"] == "txt"
    assert txt_data["status"] == "completed"
    assert txt_data["page_count"] is None

    txt_detail = client.get(f"/api/v1/documents/{txt_id}").json()
    assert len(txt_detail["pages"]) == 1
    assert txt_detail["pages"][0]["source_locator"] == "lines:1-3"
    assert "Line 2" in txt_detail["pages"][0]["cleaned_text"]

    # Verify PostgreSQL pages, chunks, source locators, and 384-d embeddings for PDF, DOCX, TXT
    with pg_engine.connect() as conn:
        pdf_page_rows = conn.execute(
            text("SELECT count(*) FROM document_pages WHERE document_id = :id"),
            {"id": pdf_id},
        ).scalar_one()
        pdf_chunks = conn.execute(
            text(
                "SELECT chunk_index, page_start, page_end, source_page_number, source_locator "
                "FROM document_chunks WHERE document_id = :id ORDER BY chunk_index"
            ),
            {"id": pdf_id},
        ).all()
        pdf_emb_dims = conn.execute(
            text(
                "SELECT vector_dims(ce.embedding) FROM chunk_embeddings ce "
                "JOIN document_chunks dc ON dc.id = ce.chunk_id "
                "WHERE dc.document_id = :id ORDER BY dc.chunk_index"
            ),
            {"id": pdf_id},
        ).scalars().all()
        assert pdf_page_rows == 2
        assert len(pdf_chunks) == 2
        assert [
            (c.page_start, c.page_end, c.source_page_number, c.source_locator)
            for c in pdf_chunks
        ] == [
            (1, 1, 1, "page:1"),
            (2, 2, 2, "page:2"),
        ]
        assert pdf_emb_dims == [384, 384]

        docx_chunks = conn.execute(
            text(
                "SELECT source_page_number, source_locator "
                "FROM document_chunks WHERE document_id = :id ORDER BY chunk_index"
            ),
            {"id": docx_id},
        ).all()
        docx_emb_dims = conn.execute(
            text(
                "SELECT vector_dims(ce.embedding) FROM chunk_embeddings ce "
                "JOIN document_chunks dc ON dc.id = ce.chunk_id "
                "WHERE dc.document_id = :id"
            ),
            {"id": docx_id},
        ).scalars().all()
        assert len(docx_chunks) == 2
        assert all(c.source_page_number is None for c in docx_chunks)
        assert all((c.source_locator or "").startswith("section:") for c in docx_chunks)
        assert docx_emb_dims == [384, 384]

        txt_chunks = conn.execute(
            text(
                "SELECT source_page_number, source_locator "
                "FROM document_chunks WHERE document_id = :id ORDER BY chunk_index"
            ),
            {"id": txt_id},
        ).all()
        txt_emb_dims = conn.execute(
            text(
                "SELECT vector_dims(ce.embedding) FROM chunk_embeddings ce "
                "JOIN document_chunks dc ON dc.id = ce.chunk_id "
                "WHERE dc.document_id = :id"
            ),
            {"id": txt_id},
        ).scalars().all()
        assert len(txt_chunks) == 1
        assert txt_chunks[0].source_page_number is None
        assert txt_chunks[0].source_locator == "lines:1-3"
        assert txt_emb_dims == [384]

    # Verify idempotent POST /reindex endpoint
    reindex_resp = client.post(f"/api/v1/documents/{pdf_id}/reindex")
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["chunk_count"] == 2
    assert reindex_resp.json()["indexing_status"] == "indexed"


def test_failed_extraction_transitions_to_failed_status(
    live_doc_client: tuple[TestClient, Path, list[uuid.UUID]],
) -> None:
    """Encrypted PDFs and invalid-UTF-8 TXT files transition cleanly to status='failed'."""
    client, _storage_dir, created_ids = live_doc_client

    enc_pdf = _build_pdf(["Secret"], encrypted=True)
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("locked.pdf", enc_pdf, "application/pdf")},
    )
    assert resp.status_code == 201
    body = resp.json()
    doc_id = uuid.UUID(body["id"])
    created_ids.append(doc_id)

    assert body["status"] == "failed"
    assert body["error_message"] is not None
    assert "encrypted" in body["error_message"].lower()

    status_resp = client.get(f"/api/v1/documents/{doc_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "failed"

    bad_txt_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("bad_encoding.txt", b"hello \xff\xfe world", "text/plain")},
    )
    assert bad_txt_resp.status_code == 201
    bad_txt_body = bad_txt_resp.json()
    created_ids.append(uuid.UUID(bad_txt_body["id"]))
    assert bad_txt_body["status"] == "failed"
    assert "utf-8" in (bad_txt_body["error_message"] or "").lower()


def test_upload_validation_rejections(
    live_doc_client: tuple[TestClient, Path, list[uuid.UUID]],
) -> None:
    """Unsupported, empty, spoofed, and oversized uploads are rejected with proper status codes."""
    client, _storage_dir, _created_ids = live_doc_client

    # Unsupported extension -> 415
    r1 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("script.py", b"print('hi')", "text/x-python")},
    )
    assert r1.status_code == 415

    # Empty file -> 400
    r2 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert r2.status_code == 400

    # Invalid PDF signature -> 400
    r3 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("spoof.pdf", b"plain text pretending to be pdf", "application/pdf")},
    )
    assert r3.status_code == 400

    # Oversized (> 2 MB configured in fixture) -> 413
    r4 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("big.txt", b"x" * (2 * 1024 * 1024 + 512), "text/plain")},
    )
    assert r4.status_code == 413


def test_list_pagination_excludes_full_text_and_handles_missing_uuid(
    live_doc_client: tuple[TestClient, Path, list[uuid.UUID]],
) -> None:
    """Document listing paginates cleanly and never embeds full extracted text."""
    client, _storage_dir, created_ids = live_doc_client

    for idx in range(3):
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": (f"doc_{idx}.txt", f"Body text {idx}".encode(), "text/plain")},
        )
        assert resp.status_code == 201
        created_ids.append(uuid.UUID(resp.json()["id"]))

    page1 = client.get("/api/v1/documents?page=1&page_size=2")
    assert page1.status_code == 200
    data = page1.json()
    assert data["page"] == 1
    assert data["page_size"] == 2
    assert data["total"] >= 3
    assert len(data["items"]) == 2
    for item in data["items"]:
        assert "pages" not in item
        assert "raw_text" not in item
        assert "cleaned_text" not in item

    # Missing UUID -> 404; invalid UUID -> 422
    missing_id = uuid.uuid4()
    assert client.get(f"/api/v1/documents/{missing_id}").status_code == 404
    assert client.get(f"/api/v1/documents/{missing_id}/status").status_code == 404
    assert client.delete(f"/api/v1/documents/{missing_id}").status_code == 404
    assert client.get("/api/v1/documents/not-a-uuid").status_code == 422


def test_delete_cascades_pages_and_cleans_storage_and_recovers_on_db_failure(
    live_doc_client: tuple[TestClient, Path, list[uuid.UUID]],
    pg_engine: Engine,
) -> None:
    """Deletion removes DB rows + cascading pages + disk files, and restores file on DB failure."""
    client, storage_dir, created_ids = live_doc_client

    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("deletable.pdf", _build_pdf(["Page A", "Page B"]), "application/pdf")},
    )
    assert resp.status_code == 201
    doc_id = uuid.UUID(resp.json()["id"])
    created_ids.append(doc_id)

    stored_file = storage_dir / "originals" / str(doc_id) / f"{doc_id}.pdf"
    assert stored_file.exists()

    # Simulate DB commit failure during deletion -> file must be restored!
    with patch("sqlalchemy.orm.session.Session.commit", side_effect=SQLAlchemyError("db fail")):
        fail_del = client.delete(f"/api/v1/documents/{doc_id}")
        assert fail_del.status_code == 503

    assert stored_file.exists()
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 200

    # Perform real deletion -> DB row, cascaded pages, and stored file must all be gone
    ok_del = client.delete(f"/api/v1/documents/{doc_id}")
    assert ok_del.status_code == 200
    assert ok_del.json()["deleted"] is True
    created_ids.remove(doc_id)

    assert not stored_file.exists()
    assert not stored_file.parent.exists()
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404

    with pg_engine.connect() as conn:
        remaining_pages = conn.execute(
            text("SELECT count(*) FROM document_pages WHERE document_id = :id"),
            {"id": doc_id},
        ).scalar_one()
        assert remaining_pages == 0


def test_upload_indexing_db_failure_marks_failed_without_partial_chunks(
    live_doc_client: tuple[TestClient, Path, list[uuid.UUID]],
    pg_engine: Engine,
) -> None:
    """If chunk/embedding DB persistence fails during upload, status is failed with 0 chunks."""
    client, _storage_dir, created_ids = live_doc_client

    with patch(
        "app.services.indexing_service.DocumentIndexingService.index_document",
        side_effect=IndexingError("Simulated chunk persistence failure."),
    ):
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("partial_fail.txt", b"Some text to index.", "text/plain")},
        )

    assert resp.status_code == 201
    body = resp.json()
    doc_id = uuid.UUID(body["id"])
    created_ids.append(doc_id)

    assert body["status"] == "failed"
    assert body["chunk_count"] == 0
    assert "persistence failure" in (body["error_message"] or "").lower()

    with pg_engine.connect() as conn:
        chunk_count = conn.execute(
            text("SELECT count(*) FROM document_chunks WHERE document_id = :id"),
            {"id": doc_id},
        ).scalar_one()
        assert chunk_count == 0
