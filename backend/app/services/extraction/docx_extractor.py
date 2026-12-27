"""DOCX text extraction service powered by python-docx."""

import zipfile
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.services.extraction.base import (
    BaseExtractor,
    ExtractedUnit,
    ExtractionResult,
    clean_extracted_text,
    sanitize_metadata_str,
)


def _is_heading_style(style_name: str | None) -> bool:
    """Return True if a DOCX paragraph style denotes a heading or title."""
    if not style_name:
        return False
    lowered = style_name.strip().lower()
    return lowered.startswith("heading") or lowered in {"title", "subtitle"}


def _extract_table_lines(table: Table) -> list[str]:
    """Extract non-empty table rows as pipe-separated lines, deduplicating merged cells."""
    lines: list[str] = []
    for row in table.rows:
        seen_cell_ids: set[int] = set()
        cell_values: list[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_cell_ids:
                continue
            seen_cell_ids.add(tc_id)
            cell_text = clean_extracted_text(cell.text).replace("\n", " ").strip()
            cell_values.append(cell_text)
        if any(cell_values):
            lines.append(" | ".join(cell_values))
    return lines


class DocxExtractor(BaseExtractor):
    """Extract ordered paragraphs, tables, and sections from DOCX files.

    DOCX does not expose reliable fixed page numbers via python-docx, so
    `page_number` and `page_count` are intentionally kept as None and stable
    section/paragraph/table source locators are recorded instead.
    """

    extraction_method = "python-docx"
    supported_extensions = (".docx",)

    def __init__(
        self,
        *,
        max_chars: int = 10_000_000,
        max_uncompressed_bytes: int = 100 * 1024 * 1024,
    ) -> None:
        self.max_chars = max_chars
        self.max_uncompressed_bytes = max_uncompressed_bytes

    def _validate_zip_safety(self, file_path: Path) -> str | None:
        """Verify DOCX ZIP container integrity and uncompressed size bounds."""
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                names = set(zf.namelist())
                if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                    return "Malformed DOCX archive: missing required Word XML parts."
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                if total_uncompressed > self.max_uncompressed_bytes:
                    return "DOCX uncompressed content exceeds the maximum allowed size."
        except (zipfile.BadZipFile, OSError, ValueError):
            return "Malformed or unreadable DOCX archive."
        return None

    def extract(self, file_path: Path) -> ExtractionResult:
        """Extract ordered paragraphs and tables grouped by detected document sections."""
        zip_error = self._validate_zip_safety(file_path)
        if zip_error is not None:
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message=zip_error,
            )

        try:
            doc = DocxDocument(str(file_path))
        except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError, OSError):
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message="Malformed or unreadable DOCX document.",
            )

        try:
            title = sanitize_metadata_str(doc.core_properties.title, max_length=512)
            author = sanitize_metadata_str(doc.core_properties.author, max_length=256)

            sections: list[dict[str, Any]] = []
            current_section: dict[str, Any] | None = None

            paragraph_index = 0
            table_index = 0
            non_empty_paragraphs = 0
            non_empty_tables = 0
            total_chars = 0

            def _ensure_section(heading_title: str | None = None) -> dict[str, Any]:
                nonlocal current_section
                if current_section is None:
                    current_section = {
                        "section_index": len(sections) + 1,
                        "section_title": heading_title,
                        "raw_blocks": [],
                        "cleaned_blocks": [],
                        "paragraph_indices": [],
                        "table_indices": [],
                        "blocks": [],
                    }
                    sections.append(current_section)
                return current_section

            for child in doc.element.body.iterchildren():
                if isinstance(child, CT_P):
                    para = Paragraph(child, doc)
                    current_p_idx = paragraph_index
                    paragraph_index += 1

                    raw_para = para.text or ""
                    cleaned_para = clean_extracted_text(raw_para)
                    if not cleaned_para:
                        continue

                    non_empty_paragraphs += 1
                    style_name = para.style.name if para.style is not None else None
                    is_heading = _is_heading_style(style_name)

                    if is_heading and current_section is not None and current_section["blocks"]:
                        current_section = None

                    section = _ensure_section(
                        heading_title=(
                            sanitize_metadata_str(cleaned_para, max_length=512)
                            if is_heading
                            else None
                        )
                    )
                    if is_heading and section["section_title"] is None:
                        section["section_title"] = sanitize_metadata_str(
                            cleaned_para, max_length=512
                        )

                    section["raw_blocks"].append(raw_para)
                    section["cleaned_blocks"].append(cleaned_para)
                    section["paragraph_indices"].append(current_p_idx)
                    section["blocks"].append(
                        {
                            "type": "heading" if is_heading else "paragraph",
                            "paragraph_index": current_p_idx,
                            "source_locator": f"paragraph:{current_p_idx}",
                            "style": style_name,
                        }
                    )
                    total_chars += len(cleaned_para)

                elif isinstance(child, CT_Tbl):
                    table = Table(child, doc)
                    current_t_idx = table_index
                    table_index += 1

                    table_lines = _extract_table_lines(table)
                    if not table_lines:
                        continue

                    non_empty_tables += 1
                    raw_table = "\n".join(table_lines)
                    cleaned_table = clean_extracted_text(raw_table)
                    section = _ensure_section()
                    section["raw_blocks"].append(raw_table)
                    section["cleaned_blocks"].append(cleaned_table)
                    section["table_indices"].append(current_t_idx)
                    section["blocks"].append(
                        {
                            "type": "table",
                            "table_index": current_t_idx,
                            "source_locator": f"table:{current_t_idx}",
                            "row_count": len(table_lines),
                        }
                    )
                    total_chars += len(cleaned_table)

                if total_chars > self.max_chars:
                    return ExtractionResult(
                        success=False,
                        extraction_method=self.extraction_method,
                        error_message=(
                            "Extracted text exceeds the maximum allowed character limit."
                        ),
                    )

            if not sections:
                return ExtractionResult(
                    success=True,
                    extraction_method=self.extraction_method,
                    units=[],
                    page_count=None,
                    title=title,
                    author=author,
                    warnings=["DOCX document contains no extractable text."],
                    metadata={
                        "is_empty": True,
                        "section_count": 0,
                        "paragraph_count": 0,
                        "table_count": 0,
                        "word_section_count": len(doc.sections),
                    },
                )

            units: list[ExtractedUnit] = []
            for sec in sections:
                sec_idx = sec["section_index"]
                p_indices: list[int] = sec["paragraph_indices"]
                t_indices: list[int] = sec["table_indices"]

                locator_parts = [f"section:{sec_idx}"]
                if p_indices:
                    if p_indices[0] == p_indices[-1]:
                        locator_parts.append(f"paragraph:{p_indices[0]}")
                    else:
                        locator_parts.append(f"paragraphs:{p_indices[0]}-{p_indices[-1]}")
                if t_indices:
                    if t_indices[0] == t_indices[-1]:
                        locator_parts.append(f"table:{t_indices[0]}")
                    else:
                        locator_parts.append(f"tables:{t_indices[0]}-{t_indices[-1]}")

                raw_text = "\n\n".join(sec["raw_blocks"])
                cleaned_text = clean_extracted_text("\n\n".join(sec["cleaned_blocks"]))

                units.append(
                    ExtractedUnit(
                        unit_index=sec_idx,
                        page_number=None,
                        source_locator=":".join(locator_parts),
                        raw_text=raw_text,
                        cleaned_text=cleaned_text,
                        section_title=sec["section_title"],
                        extraction_method=self.extraction_method,
                        needs_ocr=False,
                        warnings=[],
                        metadata={
                            "section_index": sec_idx,
                            "paragraph_indices": p_indices,
                            "table_indices": t_indices,
                            "block_count": len(sec["blocks"]),
                            "blocks": sec["blocks"],
                        },
                    )
                )

            return ExtractionResult(
                success=True,
                extraction_method=self.extraction_method,
                units=units,
                page_count=None,
                title=title,
                author=author,
                warnings=[],
                metadata={
                    "is_empty": False,
                    "section_count": len(units),
                    "paragraph_count": non_empty_paragraphs,
                    "table_count": non_empty_tables,
                    "word_section_count": len(doc.sections),
                    "total_extracted_chars": total_chars,
                },
            )
        except Exception:
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message="Failed to extract content from DOCX document.",
            )
