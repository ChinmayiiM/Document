"""Bounded, source-preserving context assembly for grounded answer generation."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.services.retrieval.retrieval_service import RetrievedChunk


@dataclass(slots=True)
class AssembledSource:
    """Single deduplicated source chunk included in the generation context."""

    source_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    text: str
    similarity: float
    source_page_number: int | None
    source_locator: str | None
    section_title: str | None
    char_start: int | None
    char_end: int | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AssembledContext:
    """Bounded, delimited evidence context ready for prompt construction."""

    sources: list[AssembledSource]
    formatted_context: str
    total_chars: int
    truncated_chunks_count: int = 0
    dropped_duplicates_count: int = 0

    def by_chunk_id(self) -> dict[uuid.UUID, AssembledSource]:
        """Return authoritative lookup map keyed by chunk UUID."""
        return {src.chunk_id: src for src in self.sources}

    def by_source_id(self) -> dict[str, AssembledSource]:
        """Return authoritative lookup map keyed by short source identifier (e.g. 'S1')."""
        return {src.source_id: src for src in self.sources}


class ContextAssembler:
    """Deduplicate retrieved chunks and format bounded, untrusted evidence blocks."""

    def __init__(
        self,
        *,
        max_context_chars: int = 12000,
        max_context_chunks: int = 8,
    ) -> None:
        self.max_context_chars = max(500, int(max_context_chars))
        self.max_context_chunks = max(1, int(max_context_chunks))

    @staticmethod
    def _sanitize_attr(value: str | None) -> str:
        """Prevent attribute injection inside XML-style source delimiters."""
        if not value:
            return ""
        return value.replace('"', "'").replace("\n", " ").replace("\r", " ").strip()

    def _format_source_block(self, source: AssembledSource, body_text: str) -> str:
        """Render a single source with immutable identity attributes bound to its text."""
        page_attr = (
            str(source.source_page_number)
            if source.source_page_number is not None
            else "null"
        )
        locator_attr = self._sanitize_attr(source.source_locator) or "none"
        filename_attr = self._sanitize_attr(source.filename)
        section_attr = self._sanitize_attr(source.section_title)

        header_parts = [
            f'id="{source.source_id}"',
            f'document_id="{source.document_id}"',
            f'chunk_id="{source.chunk_id}"',
            f'filename="{filename_attr}"',
            f'chunk_index="{source.chunk_index}"',
            f'source_page_number="{page_attr}"',
            f'source_locator="{locator_attr}"',
        ]
        if section_attr:
            header_parts.append(f'section_title="{section_attr}"')

        header = f"<source {' '.join(header_parts)}>"
        return f"{header}\n{body_text}\n</source>"

    def assemble(self, retrieved_chunks: Sequence[RetrievedChunk]) -> AssembledContext:
        """Deduplicate, bound by char/chunk limits, and format retrieved chunks."""
        seen_chunk_ids: set[uuid.UUID] = set()
        unique_chunks: list[RetrievedChunk] = []
        dropped_duplicates = 0

        for chunk in retrieved_chunks:
            if chunk.chunk_id in seen_chunk_ids:
                dropped_duplicates += 1
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            unique_chunks.append(chunk)

        sources: list[AssembledSource] = []
        blocks: list[str] = []
        used_chars = 0
        truncated_count = 0

        for chunk in unique_chunks:
            if len(sources) >= self.max_context_chunks:
                truncated_count += 1
                continue

            source_id = f"S{len(sources) + 1}"
            candidate = AssembledSource(
                source_id=source_id,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                similarity=chunk.similarity,
                source_page_number=chunk.source_page_number,
                source_locator=chunk.source_locator,
                section_title=chunk.section_title,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                metadata=dict(chunk.metadata),
            )
            block = self._format_source_block(candidate, chunk.text)
            separator_len = 2 if blocks else 0

            if used_chars + separator_len + len(block) <= self.max_context_chars:
                sources.append(candidate)
                blocks.append(block)
                used_chars += separator_len + len(block)
                continue

            # If this is the very first (highest-ranked) chunk and exceeds max_context_chars,
            # trim only the passage body while keeping the full source identity header intact.
            if not sources:
                empty_block = self._format_source_block(candidate, "")
                available_body = max(64, self.max_context_chars - len(empty_block) - 3)
                trimmed_text = chunk.text[:available_body].rstrip() + "..."
                candidate.text = trimmed_text
                trimmed_block = self._format_source_block(candidate, trimmed_text)
                sources.append(candidate)
                blocks.append(trimmed_block)
                used_chars = len(trimmed_block)
                continue

            truncated_count += 1

        formatted_context = "\n\n".join(blocks)
        return AssembledContext(
            sources=sources,
            formatted_context=formatted_context,
            total_chars=len(formatted_context),
            truncated_chunks_count=truncated_count,
            dropped_duplicates_count=dropped_duplicates,
        )
