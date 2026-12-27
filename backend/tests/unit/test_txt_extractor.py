"""Unit tests for TxtExtractor."""

import codecs
from pathlib import Path

from app.services.extraction.txt_extractor import TxtExtractor


def test_txt_utf8_multiline_and_line_locators(tmp_path: Path) -> None:
    """Extracts UTF-8 multiline content while preserving line ordering and locators."""
    txt_path = tmp_path / "notes.txt"
    content = "Line 1:   Overview\r\nLine 2: Details\r\n\r\n\r\nLine 5: Summary — UTF-8 ✓"
    txt_path.write_bytes(content.encode("utf-8"))

    result = TxtExtractor().extract(txt_path)

    assert result.success is True
    assert result.extraction_method == "plain-text"
    assert result.page_count is None
    assert len(result.units) == 1

    unit = result.units[0]
    assert unit.page_number is None
    assert unit.source_locator == "lines:1-5"
    assert "Line 1: Overview" in unit.cleaned_text
    assert "Line 5: Summary — UTF-8 ✓" in unit.cleaned_text
    assert unit.metadata["has_bom"] is False
    assert unit.metadata["line_start"] == 1
    assert unit.metadata["line_end"] == 5


def test_txt_utf8_bom_handled_cleanly(tmp_path: Path) -> None:
    """UTF-8 BOM is detected and stripped cleanly from extracted text."""
    txt_path = tmp_path / "bom.txt"
    txt_path.write_bytes(codecs.BOM_UTF8 + b"First line with BOM\nSecond line")

    result = TxtExtractor().extract(txt_path)

    assert result.success is True
    assert result.metadata["has_bom"] is True
    assert result.metadata["encoding"] == "utf-8-sig"
    assert not result.units[0].cleaned_text.startswith("\ufeff")
    assert result.units[0].cleaned_text.startswith("First line with BOM")


def test_txt_empty_and_whitespace_only(tmp_path: Path) -> None:
    """Empty and whitespace-only TXT files succeed with empty units and warnings."""
    empty_path = tmp_path / "empty.txt"
    empty_path.write_bytes(b"")
    empty_res = TxtExtractor().extract(empty_path)
    assert empty_res.success is True
    assert empty_res.units == []
    assert empty_res.metadata["is_empty"] is True

    ws_path = tmp_path / "spaces.txt"
    ws_path.write_bytes(b"   \n\t\n  ")
    ws_res = TxtExtractor().extract(ws_path)
    assert ws_res.success is True
    assert ws_res.units == []
    assert ws_res.metadata["is_empty"] is True


def test_txt_invalid_encoding_rejected_explicitly(tmp_path: Path) -> None:
    """Invalid UTF-8 bytes are rejected explicitly rather than silently corrupted."""
    bad_path = tmp_path / "latin1.txt"
    bad_path.write_bytes(b"Valid prefix \xff\xfe invalid utf8 bytes")

    result = TxtExtractor().extract(bad_path)

    assert result.success is False
    assert result.error_message is not None
    assert "utf-8" in result.error_message.lower()
