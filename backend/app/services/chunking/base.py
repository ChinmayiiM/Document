"""Common chunking strategy abstraction and canonical chunk data structures."""

import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.models.document import DocumentPage


class ChunkingStrategyName(StrEnum):
    """Supported document chunking strategy identifiers."""

    TOKEN = "token"
    RECURSIVE_CHARACTER = "recursive_character"


@dataclass(slots=True)
class ChunkSourceUnit:
    """Normalized extracted source unit fed into any chunking strategy."""

    document_id: uuid.UUID
    page_id: uuid.UUID | None
    unit_index: int
    source_page_number: int | None
    source_locator: str | None
    section_title: str | None
    text: str
    extraction_method: str = "native"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_document_page(cls, page: DocumentPage) -> "ChunkSourceUnit":
        """Build a ChunkSourceUnit from a persisted DocumentPage ORM instance."""
        preferred_text = page.cleaned_text if page.cleaned_text is not None else page.raw_text
        return cls(
            document_id=page.document_id,
            page_id=page.id,
            unit_index=page.page_number,
            source_page_number=page.source_page_number,
            source_locator=page.source_locator,
            section_title=page.section_title,
            text=preferred_text or "",
            extraction_method=page.extraction_method,
            metadata=dict(page.metadata_json or {}),
        )


@dataclass(slots=True)
class GeneratedChunk:
    """Canonical text chunk produced by any chunking strategy."""

    document_id: uuid.UUID
    page_id: uuid.UUID | None
    chunk_index: int
    page_start: int | None
    page_end: int | None
    source_page_number: int | None
    source_locator: str | None
    section_title: str | None
    content: str
    token_count: int
    char_start: int | None
    char_end: int | None
    strategy_name: str = ChunkingStrategyName.TOKEN.value
    metadata: dict[str, Any] = field(default_factory=dict)


def locate_char_offsets(
    source_text: str,
    chunk_text: str,
    search_cursor: int,
) -> tuple[int | None, int | None, int]:
    """Compute best-effort character offsets of `chunk_text` inside `source_text`."""
    if not source_text or not chunk_text:
        return None, None, search_cursor

    pos = source_text.find(chunk_text, search_cursor)
    if pos == -1:
        pos = source_text.find(chunk_text)
    if pos != -1:
        end_pos = pos + len(chunk_text)
        return pos, end_pos, max(search_cursor, pos + 1)

    anchor = chunk_text[: min(48, len(chunk_text))].strip()
    if anchor:
        anchor_pos = source_text.find(anchor, search_cursor)
        if anchor_pos == -1:
            anchor_pos = source_text.find(anchor)
        if anchor_pos != -1:
            end_pos = min(len(source_text), anchor_pos + len(chunk_text))
            return anchor_pos, end_pos, max(search_cursor, anchor_pos + 1)

    return None, None, search_cursor


class BaseChunkingStrategy(ABC):
    """Abstract interface implemented by all document chunking strategies."""

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Stable identifier of the chunking strategy."""

    @property
    @abstractmethod
    def strategy_config(self) -> dict[str, Any]:
        """JSON-serializable snapshot of the parameters used by this strategy."""

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split a single source unit's text into deterministic chunk strings."""

    @abstractmethod
    def chunk_source_units(
        self,
        units: Sequence[ChunkSourceUnit],
    ) -> list[GeneratedChunk]:
        """Chunk an ordered sequence of source units without merging unrelated units."""

    def chunk_document_pages(
        self,
        pages: Sequence[DocumentPage],
    ) -> list[GeneratedChunk]:
        """Convert persisted DocumentPage rows into deterministic GeneratedChunk records."""
        units = [ChunkSourceUnit.from_document_page(page) for page in pages]
        return self.chunk_source_units(units)
