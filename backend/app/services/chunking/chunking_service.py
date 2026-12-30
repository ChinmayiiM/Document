"""Token-aware, source-preserving document chunking strategy."""

import re
from collections.abc import Sequence
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ChunkingError
from app.services.chunking.base import (
    BaseChunkingStrategy,
    ChunkingStrategyName,
    ChunkSourceUnit,
    GeneratedChunk,
    locate_char_offsets,
)
from app.services.chunking.tokenizer import TokenizerProtocol, get_tokenizer

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class ChunkingService(BaseChunkingStrategy):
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

    @property
    def strategy_name(self) -> str:
        """Stable identifier for the token-aware chunking strategy."""
        return ChunkingStrategyName.TOKEN.value

    @property
    def strategy_config(self) -> dict[str, Any]:
        """Return JSON-serializable parameters used by this strategy."""
        return {
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "tokenizer": self.tokenizer.name,
        }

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

            sub_parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for s_idx, sub in enumerate(sub_parts):
                sub_joiner = para_joiner if s_idx == 0 else " "
                if self.tokenizer.count_tokens(sub) <= self.chunk_size_tokens:
                    segments.append((sub, sub_joiner))
                else:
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
        return locate_char_offsets(source_text, chunk_text, search_cursor)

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

                char_start, char_end, search_cursor = locate_char_offsets(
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
                    "chunking_strategy": self.strategy_name,
                    "chunking_config": dict(self.strategy_config),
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
                        strategy_name=self.strategy_name,
                        metadata=chunk_meta,
                    )
                )
                chunk_index += 1

        return generated
