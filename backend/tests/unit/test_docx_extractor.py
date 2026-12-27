"""Unit tests for DocxExtractor (python-docx)."""

from pathlib import Path

from docx import Document as DocxDocument

from app.services.extraction.docx_extractor import DocxExtractor


def test_docx_paragraphs_tables_sections_and_ordering(tmp_path: Path) -> None:
    """Extracts headings, paragraphs, and tables in exact order without inventing page numbers."""
    docx_path = tmp_path / "structured.docx"
    doc = DocxDocument()
    doc.core_properties.title = "Operations Handbook"
    doc.core_properties.author = "Platform Team"

    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("First paragraph with   extra   spaces.")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Target"
    table.cell(1, 0).text = "Latency"
    table.cell(1, 1).text = "< 200ms"

    doc.add_heading("Deployment", level=1)
    doc.add_paragraph("Run docker compose up.")
    doc.save(docx_path)

    result = DocxExtractor().extract(docx_path)

    assert result.success is True
    assert result.extraction_method == "python-docx"
    assert result.page_count is None
    assert result.title == "Operations Handbook"
    assert result.author == "Platform Team"
    assert len(result.units) == 2

    sec1, sec2 = result.units
    assert sec1.page_number is None
    assert sec2.page_number is None
    assert sec1.section_title == "Introduction"
    assert sec2.section_title == "Deployment"
    assert sec1.source_locator.startswith("section:1:")
    assert "table:0" in sec1.source_locator
    assert "First paragraph with extra spaces." in sec1.cleaned_text
    assert "Metric | Target" in sec1.cleaned_text
    assert "Latency | < 200ms" in sec1.cleaned_text

    # Verify ordering: paragraph appears before table in section 1
    assert sec1.cleaned_text.index("First paragraph") < sec1.cleaned_text.index("Metric | Target")
    assert "Run docker compose up." in sec2.cleaned_text
    assert sec1.metadata["paragraph_indices"] == [0, 1]
    assert sec1.metadata["table_indices"] == [0]


def test_docx_empty_document(tmp_path: Path) -> None:
    """Empty DOCX succeeds with zero units and a clear warning."""
    docx_path = tmp_path / "empty.docx"
    doc = DocxDocument()
    doc.save(docx_path)

    result = DocxExtractor().extract(docx_path)

    assert result.success is True
    assert result.page_count is None
    assert result.units == []
    assert result.metadata["is_empty"] is True
    assert any("no extractable text" in w.lower() for w in result.warnings)


def test_docx_malformed_file(tmp_path: Path) -> None:
    """Malformed DOCX files fail gracefully with a clear error message."""
    docx_path = tmp_path / "corrupt.docx"
    docx_path.write_bytes(b"PK\x03\x04corrupted_zip_data")

    result = DocxExtractor().extract(docx_path)

    assert result.success is False
    assert result.error_message is not None
