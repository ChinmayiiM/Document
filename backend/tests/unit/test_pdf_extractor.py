"""Unit tests for PdfExtractor (PyMuPDF)."""

import io
from pathlib import Path

import pymupdf
from PIL import Image

from app.services.extraction.pdf_extractor import PdfExtractor


def test_pdf_multipage_extraction_and_page_ordering(tmp_path: Path) -> None:
    """Extracts all pages in exact 1-based order with raw and cleaned text."""
    pdf_path = tmp_path / "multipage.pdf"
    doc = pymupdf.open()
    doc.set_metadata({"title": "Architecture Spec", "author": "Engineering"})

    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page One   Title\n\n\nDetails on page 1.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page Two Content\nSecond line.")
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Page Three Summary.")
    doc.save(pdf_path)
    doc.close()

    extractor = PdfExtractor()
    result = extractor.extract(pdf_path)

    assert result.success is True
    assert result.extraction_method == "pymupdf"
    assert result.page_count == 3
    assert result.title == "Architecture Spec"
    assert result.author == "Engineering"
    assert len(result.units) == 3
    assert [u.page_number for u in result.units] == [1, 2, 3]
    assert [u.source_locator for u in result.units] == ["page:1", "page:2", "page:3"]
    assert "Page One Title" in result.units[0].cleaned_text
    assert "Page Two Content" in result.units[1].cleaned_text
    assert "Page Three Summary." in result.units[2].cleaned_text
    assert all(not u.needs_ocr for u in result.units)


def test_pdf_empty_page_warning(tmp_path: Path) -> None:
    """Empty PDF pages are preserved in ordering and emit explicit warnings."""
    pdf_path = tmp_path / "with_blank.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Cover page text")
    doc.new_page()  # Blank page 2
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Third page text")
    doc.save(pdf_path)
    doc.close()

    result = PdfExtractor().extract(pdf_path)

    assert result.success is True
    assert result.page_count == 3
    assert result.units[1].page_number == 2
    assert result.units[1].cleaned_text == ""
    assert result.units[1].needs_ocr is False
    assert any("no extractable text" in w.lower() for w in result.units[1].warnings)
    assert result.metadata["empty_pages"] == [2]


def test_pdf_scanned_image_only_page_detection(tmp_path: Path) -> None:
    """Image-only pages are flagged with needs_ocr=True and clear OCR warnings."""
    pdf_path = tmp_path / "scanned.pdf"
    img_buf = io.BytesIO()
    Image.new("RGB", (200, 100), color=(240, 240, 240)).save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 250, 150), stream=img_bytes)
    doc.save(pdf_path)
    doc.close()

    result = PdfExtractor().extract(pdf_path)

    assert result.success is True
    assert result.page_count == 1
    assert result.needs_ocr is True
    assert result.units[0].needs_ocr is True
    assert result.metadata["ocr_required_pages"] == [1]
    assert result.metadata["ocr_implemented"] is False
    assert any("ocr" in w.lower() for w in result.units[0].warnings)


def test_pdf_encrypted_rejected_safely(tmp_path: Path) -> None:
    """Encrypted/password-protected PDFs return a structured extraction failure."""
    pdf_path = tmp_path / "encrypted.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential content")
    doc.save(
        pdf_path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner456",
    )
    doc.close()

    result = PdfExtractor().extract(pdf_path)

    assert result.success is False
    assert result.error_message is not None
    assert "encrypted" in result.error_message.lower()


def test_pdf_malformed_rejected_safely(tmp_path: Path) -> None:
    """Malformed PDF files fail gracefully without raising unhandled exceptions."""
    pdf_path = tmp_path / "malformed.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\nThis is corrupted garbage %%%EOF")

    result = PdfExtractor().extract(pdf_path)

    assert result.success is False
    assert result.error_message is not None
