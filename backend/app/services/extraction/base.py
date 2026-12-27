"""Shared extraction interfaces, result dataclasses, and text normalization helpers."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_extracted_text(text: str) -> str:
    """Normalize line endings and redundant whitespace without destroying structure."""
    if not text:
        return ""
    normalized = text.replace("\x00", "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _EXCESS_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def sanitize_metadata_str(value: str | None, *, max_length: int) -> str | None:
    """Trim and bound optional document metadata strings safely."""
    if not value:
        return None
    cleaned = clean_extracted_text(value).replace("\n", " ").strip()
    if not cleaned:
        return None
    return cleaned[:max_length]


@dataclass(slots=True)
class ExtractedUnit:
    """A single ordered unit of extracted document text with source-location metadata."""

    unit_index: int
    source_locator: str
    raw_text: str
    cleaned_text: str
    extraction_method: str
    page_number: int | None = None
    section_title: str | None = None
    needs_ocr: bool = False
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        """Return character count of the cleaned text."""
        return len(self.cleaned_text)


@dataclass(slots=True)
class ExtractionResult:
    """Structured outcome of a document extraction operation."""

    success: bool
    extraction_method: str
    units: list[ExtractedUnit] = field(default_factory=list)
    page_count: int | None = None
    title: str | None = None
    author: str | None = None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None

    @property
    def needs_ocr(self) -> bool:
        """Return True if any extracted unit requires OCR."""
        return any(unit.needs_ocr for unit in self.units)


class BaseExtractor(ABC):
    """Abstract base class for format-specific document extractors.

    Designed for extensibility so future phases can plug in OCR-backed extractors
    without altering the storage or persistence layers.
    """

    extraction_method: str = "native"
    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def extract(self, file_path: Path) -> ExtractionResult:
        """Extract ordered text units and source metadata from a stored document file."""
