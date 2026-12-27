"""Plain-text (TXT) extraction service supporting UTF-8 and UTF-8 BOM."""

import codecs
from pathlib import Path

from app.services.extraction.base import (
    BaseExtractor,
    ExtractedUnit,
    ExtractionResult,
    clean_extracted_text,
)


class TxtExtractor(BaseExtractor):
    """Extract line-ordered text and line-range source locators from UTF-8 TXT files."""

    extraction_method = "plain-text"
    supported_extensions = (".txt",)

    def __init__(
        self,
        *,
        max_chars: int = 10_000_000,
        lines_per_unit: int = 500,
    ) -> None:
        self.max_chars = max_chars
        self.lines_per_unit = max(1, lines_per_unit)

    def extract(self, file_path: Path) -> ExtractionResult:
        """Decode UTF-8/UTF-8-BOM text strictly and preserve line-based locators."""
        try:
            raw_bytes = file_path.read_bytes()
        except OSError:
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message="Failed to read TXT document from storage.",
            )

        if len(raw_bytes) == 0:
            return ExtractionResult(
                success=True,
                extraction_method=self.extraction_method,
                units=[],
                page_count=None,
                warnings=["TXT file is empty."],
                metadata={
                    "is_empty": True,
                    "has_bom": False,
                    "encoding": "utf-8",
                    "line_count": 0,
                },
            )

        has_bom = raw_bytes.startswith(codecs.BOM_UTF8)
        encoding = "utf-8-sig" if has_bom else "utf-8"

        try:
            decoded_text = raw_bytes.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message=(
                    "TXT file contains invalid UTF-8 byte sequences and cannot be decoded."
                ),
            )

        if len(decoded_text) > self.max_chars:
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message="TXT content exceeds the maximum allowed character limit.",
            )

        normalized_newlines = decoded_text.replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized_newlines.split("\n")
        total_lines = len(lines)

        if not clean_extracted_text(normalized_newlines):
            return ExtractionResult(
                success=True,
                extraction_method=self.extraction_method,
                units=[],
                page_count=None,
                warnings=["TXT file contains only whitespace."],
                metadata={
                    "is_empty": True,
                    "has_bom": has_bom,
                    "encoding": encoding,
                    "line_count": total_lines,
                },
            )

        units: list[ExtractedUnit] = []
        unit_index = 1
        total_cleaned_chars = 0

        for start_idx in range(0, total_lines, self.lines_per_unit):
            chunk_lines = lines[start_idx : start_idx + self.lines_per_unit]
            line_start = start_idx + 1
            line_end = start_idx + len(chunk_lines)
            raw_segment = "\n".join(chunk_lines)
            cleaned_segment = clean_extracted_text(raw_segment)
            total_cleaned_chars += len(cleaned_segment)

            source_locator = (
                f"line:{line_start}" if line_start == line_end else f"lines:{line_start}-{line_end}"
            )

            units.append(
                ExtractedUnit(
                    unit_index=unit_index,
                    page_number=None,
                    source_locator=source_locator,
                    raw_text=raw_segment,
                    cleaned_text=cleaned_segment,
                    section_title=None,
                    extraction_method=self.extraction_method,
                    needs_ocr=False,
                    warnings=[],
                    metadata={
                        "line_start": line_start,
                        "line_end": line_end,
                        "line_count": len(chunk_lines),
                        "has_bom": has_bom,
                        "encoding": encoding,
                    },
                )
            )
            unit_index += 1

        return ExtractionResult(
            success=True,
            extraction_method=self.extraction_method,
            units=units,
            page_count=None,
            warnings=[],
            metadata={
                "is_empty": False,
                "has_bom": has_bom,
                "encoding": encoding,
                "line_count": total_lines,
                "total_extracted_chars": total_cleaned_chars,
            },
        )
