"""Unit tests for DocumentStorageService validation, streaming, and recoverable deletion."""

import hashlib
import io
import uuid
import zipfile
from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument

from app.core.config import Settings
from app.core.exceptions import (
    InvalidDocumentError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.services.document_storage_service import DocumentStorageService


def _make_pdf_bytes(text: str = "Hello PDF") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(text: str = "Hello DOCX") -> bytes:
    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph(text)
    doc.save(buf)
    return buf.getvalue()


def _make_service(tmp_path: Path, max_upload_size_mb: int = 5) -> DocumentStorageService:
    settings = Settings(
        _env_file=None,
        storage_dir=str(tmp_path / "storage"),
        max_upload_size_mb=max_upload_size_mb,
    )
    return DocumentStorageService(settings)


def test_save_valid_pdf_docx_txt_and_checksum(tmp_path: Path) -> None:
    """Valid PDF, DOCX, and TXT streams are validated, hashed, and stored atomically."""
    service = _make_service(tmp_path)

    samples = [
        ("report.pdf", "application/pdf", _make_pdf_bytes(), ".pdf"),
        (
            "notes.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            _make_docx_bytes(),
            ".docx",
        ),
        ("readme.txt", "text/plain; charset=utf-8", b"Hello plain text\nLine 2", ".txt"),
    ]

    for filename, mime, payload, expected_ext in samples:
        doc_id = uuid.uuid4()
        stored = service.save_uploaded_stream(
            document_id=doc_id,
            file_stream=io.BytesIO(payload),
            raw_filename=filename,
            declared_mime_type=mime,
        )
        assert stored.document_id == doc_id
        assert stored.original_filename == filename
        assert stored.file_extension == expected_ext
        assert stored.stored_filename == f"{doc_id}{expected_ext}"
        assert stored.file_size_bytes == len(payload)
        assert stored.checksum_sha256 == hashlib.sha256(payload).hexdigest()
        assert stored.absolute_path.exists()
        assert stored.absolute_path.read_bytes() == payload


def test_reject_unsupported_extension_and_mismatched_mime(tmp_path: Path) -> None:
    """Unsupported extensions and incompatible MIME types are rejected with 415."""
    service = _make_service(tmp_path)

    with pytest.raises(UnsupportedMediaTypeError):
        service.save_uploaded_stream(
            document_id=uuid.uuid4(),
            file_stream=io.BytesIO(b"<html>bad</html>"),
            raw_filename="page.html",
            declared_mime_type="text/html",
        )

    with pytest.raises(UnsupportedMediaTypeError):
        service.save_uploaded_stream(
            document_id=uuid.uuid4(),
            file_stream=io.BytesIO(_make_pdf_bytes()),
            raw_filename="fake.pdf",
            declared_mime_type="image/png",
        )


def test_reject_invalid_signatures(tmp_path: Path) -> None:
    """Files whose content signatures do not match their extensions are rejected."""
    service = _make_service(tmp_path)

    # Plain text renamed to .pdf
    with pytest.raises(InvalidDocumentError):
        service.save_uploaded_stream(
            document_id=uuid.uuid4(),
            file_stream=io.BytesIO(b"Not actually a PDF"),
            raw_filename="spoofed.pdf",
            declared_mime_type="application/pdf",
        )

    # Generic ZIP without Word XML renamed to .docx
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("hello.txt", "not a docx")
    with pytest.raises(InvalidDocumentError):
        service.save_uploaded_stream(
            document_id=uuid.uuid4(),
            file_stream=io.BytesIO(zip_buf.getvalue()),
            raw_filename="not_word.docx",
            declared_mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

    # PDF bytes renamed to .txt
    with pytest.raises(InvalidDocumentError):
        service.save_uploaded_stream(
            document_id=uuid.uuid4(),
            file_stream=io.BytesIO(_make_pdf_bytes()),
            raw_filename="binary.txt",
            declared_mime_type="text/plain",
        )


def test_reject_empty_and_oversized_files(tmp_path: Path) -> None:
    """Empty files fail with 400 and oversized files fail with 413 without leaving temp files."""
    service = _make_service(tmp_path, max_upload_size_mb=1)

    with pytest.raises(InvalidDocumentError):
        service.save_uploaded_stream(
            document_id=uuid.uuid4(),
            file_stream=io.BytesIO(b""),
            raw_filename="empty.txt",
            declared_mime_type="text/plain",
        )

    oversized = b"a" * (1024 * 1024 + 128)
    with pytest.raises(PayloadTooLargeError):
        service.save_uploaded_stream(
            document_id=uuid.uuid4(),
            file_stream=io.BytesIO(oversized),
            raw_filename="huge.txt",
            declared_mime_type="text/plain",
        )

    # Ensure no lingering temporary files remain
    assert list(service.tmp_root.glob("*")) == []


def test_duplicate_and_unsafe_filenames(tmp_path: Path) -> None:
    """Duplicate filenames do not collide and path traversal filenames are sanitized."""
    service = _make_service(tmp_path)

    first = service.save_uploaded_stream(
        document_id=uuid.uuid4(),
        file_stream=io.BytesIO(b"version 1"),
        raw_filename="notes.txt",
        declared_mime_type="text/plain",
    )
    second = service.save_uploaded_stream(
        document_id=uuid.uuid4(),
        file_stream=io.BytesIO(b"version 2"),
        raw_filename="notes.txt",
        declared_mime_type="text/plain",
    )
    assert first.absolute_path != second.absolute_path
    assert first.absolute_path.read_bytes() == b"version 1"
    assert second.absolute_path.read_bytes() == b"version 2"

    traversal = service.save_uploaded_stream(
        document_id=uuid.uuid4(),
        file_stream=io.BytesIO(b"safe content"),
        raw_filename="../../etc/passwd/../../evil.txt",
        declared_mime_type="text/plain",
    )
    assert traversal.original_filename == "evil.txt"
    assert traversal.absolute_path.resolve().is_relative_to(service.originals_root)

    with pytest.raises(InvalidDocumentError):
        service.resolve_safe_path("../../outside.txt")


def test_recoverable_two_phase_deletion(tmp_path: Path) -> None:
    """Staged deletion can be restored on DB failure or committed on DB success."""
    service = _make_service(tmp_path)
    doc_id = uuid.uuid4()
    stored = service.save_uploaded_stream(
        document_id=doc_id,
        file_stream=io.BytesIO(b"delete me"),
        raw_filename="temp.txt",
        declared_mime_type="text/plain",
    )

    staged = service.stage_delete(doc_id, stored.relative_storage_path)
    assert not stored.absolute_path.exists()
    assert staged.staged_dir is not None and staged.staged_dir.exists()

    # Simulate DB failure rollback -> restore file
    service.restore_staged_delete(staged)
    assert stored.absolute_path.exists()

    # Now stage and commit permanently
    staged_again = service.stage_delete(doc_id, stored.relative_storage_path)
    service.commit_staged_delete(staged_again)
    assert not stored.absolute_path.exists()
    assert staged_again.staged_dir is not None and not staged_again.staged_dir.exists()
