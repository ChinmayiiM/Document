"""Token-aware, source-preserving document chunking service."""

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ChunkingError
from app.models.document import DocumentPage
from app.services.chunking.tokenizer import TokenizerProtocol, get_tokenizer

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(slots=True)
class ChunkSourceUnit:
    """Normalized extracted source unit fed into the chunking service."""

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
    """Deterministic text chunk with exact token count and source citation metadata."""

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
    metadata: dict[str, Any] = field(default_factory=dict)


class ChunkingService:
    """Split extracted source units into token-bounded overlapping chunks.

    Each chunk stays strictly within its originating source unit (PDF page,
    DOCX section, or TXT line range) so downstream citation attribution remains
    exact and verifiable.
    """

    def __init__(
        self,
        *,
        tokenizer: TokenizerProtocol,
        chunk_size_tokens: int = 800,
        chunk_overlap_tokens: int = 120,
    ) -> None:
        if chunk_size_tokens < 1:
            raise ChunkingError("chunk_size_tokens must be at least 1.")
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ChunkingError(
                "chunk_overlap_tokens must be >= 0 and strictly less than chunk_size_tokens."
            )
        self.tokenizer = tokenizer
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        tokenizer: TokenizerProtocol | None = None,
    ) -> "ChunkingService":
        """Construct a ChunkingService from application Settings."""
        resolved_tokenizer = tokenizer or get_tokenizer(settings.resolved_tokenizer_model)
        return cls(
            tokenizer=resolved_tokenizer,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )

    def _split_long_segment_by_tokens(self, text: str) -> list[str]:
        """Split a single segment exceeding chunk_size_tokens using overlapping token windows."""
        token_ids = self.tokenizer.encode(text)
        if not token_ids:
            return []

        stride = self.chunk_size_tokens - self.chunk_overlap_tokens
        pieces: list[str] = []
        start = 0
        total = len(token_ids)

        while start < total:
            end = min(start + self.chunk_size_tokens, total)
            decoded = self.tokenizer.decode(token_ids[start:end]).strip()
            if decoded:
                pieces.append(decoded)
            if end >= total:
                break
            start += stride

        return pieces

    def _break_into_atomic_segments(self, text: str) -> list[tuple[str, str]]:
        """Break text into (segment_text, joiner_before) preserving paragraph boundaries."""
        paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]
        segments: list[tuple[str, str]] = []

        for p_idx, para in enumerate(paragraphs):
            para_joiner = "\n\n" if p_idx > 0 else ""
            if self.tokenizer.count_tokens(para) <= self.chunk_size_tokens:
                segments.append((para, para_joiner))
                continue

            # Paragraph exceeds chunk size: try sentence/line splits first.
            sub_parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for s_idx, sub in enumerate(sub_parts):
                sub_joiner = para_joiner if s_idx == 0 else " "
                if self.tokenizer.count_tokens(sub) <= self.chunk_size_tokens:
                    segments.append((sub, sub_joiner))
                else:
                    # Single sentence/run exceeds chunk size: split by exact token windows.
                    token_pieces = self._split_long_segment_by_tokens(sub)
                    for t_idx, piece in enumerate(token_pieces):
                        segments.append((piece, sub_joiner if t_idx == 0 else " "))

        return segments

    def _compute_overlap_prefix(
        self,
        current_parts: list[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        """Select trailing segments (or trailing tokens) up to chunk_overlap_tokens."""
        if self.chunk_overlap_tokens <= 0 or not current_parts:
            return []

        selected: list[tuple[str, str]] = []
        selected_tokens = 0

        for seg_text, seg_joiner in reversed(current_parts):
            seg_tokens = self.tokenizer.count_tokens(seg_text)
            if selected_tokens + seg_tokens <= self.chunk_overlap_tokens:
                selected.append((seg_text, seg_joiner))
                selected_tokens += seg_tokens
            elif not selected:
                # Trailing segment alone is larger than overlap budget: slice trailing tokens.
                token_ids = self.tokenizer.encode(seg_text)
                tail_ids = token_ids[-self.chunk_overlap_tokens :]
                tail_text = self.tokenizer.decode(tail_ids).strip()
                if tail_text:
                    selected.append((tail_text, ""))
                break
            else:
                break

        selected.reverse()
        if selected:
            # First segment in the new chunk never needs a leading joiner.
            selected[0] = (selected[0][0], "")
        return selected

    @staticmethod
    def _join_parts(parts: list[tuple[str, str]]) -> str:
        """Assemble chunk text from (text, joiner) pairs."""
        if not parts:
            return ""
        out: list[str] = [parts[0][0]]
        for seg_text, seg_joiner in parts[1:]:
            out.append(seg_joiner or " ")
            out.append(seg_text)
        return "".join(out).strip()

    def split_text(self, text: str) -> list[str]:
        """Split a single source unit's text into deterministic overlapping chunk strings."""
        cleaned = text.strip()
        if not cleaned:
            return []

        if self.tokenizer.count_tokens(cleaned) <= self.chunk_size_tokens:
            return [cleaned]

        segments = self._break_into_atomic_segments(cleaned)
        if not segments:
            return []

        chunks: list[str] = []
        current_parts: list[tuple[str, str]] = []

        for seg_text, seg_joiner in segments:
            candidate_parts = (
                [*current_parts, (seg_text, seg_joiner)]
                if current_parts
                else [(seg_text, "")]
            )
            candidate_text = self._join_parts(candidate_parts)
            candidate_tokens = self.tokenizer.count_tokens(candidate_text)

            if candidate_tokens <= self.chunk_size_tokens:
                current_parts = candidate_parts
                continue

            if current_parts:
                flushed = self._join_parts(current_parts)
                if flushed:
                    chunks.append(flushed)

                overlap_parts = self._compute_overlap_prefix(current_parts)
                # Ensure overlap + new segment fits; otherwise drop overlap to guarantee progress.
                merged_parts = [*overlap_parts, (seg_text, seg_joiner or " ")]
                if (
                    overlap_parts
                    and self.tokenizer.count_tokens(self._join_parts(merged_parts))
                    <= self.chunk_size_tokens
                ):
                    current_parts = merged_parts
                else:
                    current_parts = [(seg_text, "")]
            else:
                current_parts = [(seg_text, "")]

        if current_parts:
            flushed = self._join_parts(current_parts)
            if flushed and (not chunks or flushed != chunks[-1]):
                chunks.append(flushed)

        return chunks

    @staticmethod
    def _locate_char_offsets(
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

        # Fallback: locate using a short anchor prefix when whitespace/tokenization shifted.
        anchor = chunk_text[: min(48, len(chunk_text))].strip()
        if anchor:
            anchor_pos = source_text.find(anchor, search_cursor)
            if anchor_pos == -1:
                anchor_pos = source_text.find(anchor)
            if anchor_pos != -1:
                end_pos = min(len(source_text), anchor_pos + len(chunk_text))
                return anchor_pos, end_pos, max(search_cursor, anchor_pos + 1)

        return None, None, search_cursor

    def chunk_source_units(
        self,
        units: Sequence[ChunkSourceUnit],
    ) -> list[GeneratedChunk]:
        """Chunk an ordered sequence of source units without merging unrelated units."""
        ordered_units = sorted(units, key=lambda u: u.unit_index)
        generated: list[GeneratedChunk] = []
        chunk_index = 0

        for unit in ordered_units:
            source_text = unit.text.strip()
            if not source_text:
                continue

            chunk_texts = self.split_text(source_text)
            search_cursor = 0

            for chunk_in_unit_idx, chunk_text in enumerate(chunk_texts):
                cleaned_chunk = chunk_text.strip()
                if not cleaned_chunk:
                    continue

                token_count = self.tokenizer.count_tokens(cleaned_chunk)
                if token_count <= 0:
                    continue

                char_start, char_end, search_cursor = self._locate_char_offsets(
                    source_text=source_text,
                    chunk_text=cleaned_chunk,
                    search_cursor=search_cursor,
                )

                chunk_meta: dict[str, Any] = {
                    "document_id": str(unit.document_id),
                    "page_id": str(unit.page_id) if unit.page_id is not None else None,
                    "unit_index": unit.unit_index,
                    "chunk_in_unit_index": chunk_in_unit_idx,
                    "source_page_number": unit.source_page_number,
                    "source_locator": unit.source_locator,
                    "section_title": unit.section_title,
                    "extraction_method": unit.extraction_method,
                    "tokenizer": self.tokenizer.name,
                }
                if unit.metadata:
                    chunk_meta["source_metadata"] = dict(unit.metadata)

                generated.append(
                    GeneratedChunk(
                        document_id=unit.document_id,
                        page_id=unit.page_id,
                        chunk_index=chunk_index,
                        page_start=unit.source_page_number,
                        page_end=unit.source_page_number,
                        source_page_number=unit.source_page_number,
                        source_locator=unit.source_locator,
                        section_title=unit.section_title,
                        content=cleaned_chunk,
                        token_count=token_count,
                        char_start=char_start,
                        char_end=char_end,
                        metadata=chunk_meta,
                    )
                )
                chunk_index += 1

        return generated

    def chunk_document_pages(
        self,
        pages: Sequence[DocumentPage],
    ) -> list[GeneratedChunk]:
        """Convert persisted DocumentPage rows into deterministic GeneratedChunk records."""
        units = [ChunkSourceUnit.from_document_page(page) for page in pages]
        return self.chunk_source_units(units)
