"""Recursive character-based, source-preserving document chunking strategy."""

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
from app.services.chunking.tokenizer import TokenizerProtocol

DEFAULT_RECURSIVE_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
)


class RecursiveCharacterChunkingStrategy(BaseChunkingStrategy):
    """Split extracted source units recursively by character-bounded semantic boundaries.

    Preference order:
    1. Paragraph breaks (`\\n\\n`)
    2. Single line breaks (`\\n`)
    3. Sentence boundaries (`. `, `! `, `? `)
    4. Clause / phrase boundaries (`; `, `, `)
    5. Whitespace (` `)
    6. Exact character slices (`""`)

    Each chunk stays strictly within its originating source unit (PDF page,
    DOCX section, or TXT line range) so citation attribution stays exact.
    """

    def __init__(
        self,
        *,
        chunk_size_chars: int = 1000,
        chunk_overlap_chars: int = 150,
        separators: Sequence[str] | None = None,
        tokenizer: TokenizerProtocol | None = None,
    ) -> None:
        if chunk_size_chars < 1:
            raise ChunkingError("chunk_size_chars must be at least 1.")
        if chunk_overlap_chars < 0 or chunk_overlap_chars >= chunk_size_chars:
            raise ChunkingError(
                "chunk_overlap_chars must be >= 0 and strictly less than chunk_size_chars."
            )
        resolved_separators = (
            tuple(separators) if separators is not None else DEFAULT_RECURSIVE_SEPARATORS
        )
        if not resolved_separators:
            raise ChunkingError("separators must contain at least one entry.")

        self.chunk_size_chars = chunk_size_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self.separators = resolved_separators
        self.tokenizer = tokenizer

    @property
    def strategy_name(self) -> str:
        """Stable identifier for the recursive character chunking strategy."""
        return ChunkingStrategyName.RECURSIVE_CHARACTER.value

    @property
    def strategy_config(self) -> dict[str, Any]:
        """Return JSON-serializable parameters used by this strategy."""
        return {
            "chunk_size_chars": self.chunk_size_chars,
            "chunk_overlap_chars": self.chunk_overlap_chars,
            "separators": list(self.separators),
            "tokenizer": self.tokenizer.name if self.tokenizer is not None else None,
        }

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        tokenizer: TokenizerProtocol | None = None,
    ) -> "RecursiveCharacterChunkingStrategy":
        """Construct a RecursiveCharacterChunkingStrategy from application Settings."""
        return cls(
            chunk_size_chars=settings.recursive_chunk_size_chars,
            chunk_overlap_chars=settings.recursive_chunk_overlap_chars,
            tokenizer=tokenizer,
        )

    def _measure_token_count(self, text: str) -> int:
        """Return exact tokenizer count when available, else deterministic word count."""
        if self.tokenizer is not None:
            return self.tokenizer.count_tokens(text)
        return max(1, len(text.split())) if text.strip() else 0

    def _split_recursive(self, text: str, sep_index: int) -> list[str]:
        """Recursively break `text` into pieces each <= chunk_size_chars."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size_chars:
            return [cleaned]

        if sep_index >= len(self.separators):
            return self._slice_by_chars(cleaned)

        sep = self.separators[sep_index]
        if sep == "":
            return self._slice_by_chars(cleaned)

        if sep not in cleaned:
            return self._split_recursive(cleaned, sep_index + 1)

        raw_parts = cleaned.split(sep)
        # Reattach non-whitespace punctuation/line separators cleanly to preserve source text.
        pieces: list[str] = []
        keep_suffix = sep if sep in (". ", "! ", "? ", "; ", ", ") else ""
        for idx, part in enumerate(raw_parts):
            rebuilt = part + (keep_suffix if keep_suffix and idx < len(raw_parts) - 1 else "")
            rebuilt = rebuilt.strip()
            if rebuilt:
                pieces.append(rebuilt)

        if len(pieces) <= 1:
            return self._split_recursive(cleaned, sep_index + 1)

        result: list[str] = []
        for piece in pieces:
            if len(piece) <= self.chunk_size_chars:
                result.append(piece)
            else:
                result.extend(self._split_recursive(piece, sep_index + 1))
        return result

    def _slice_by_chars(self, text: str) -> list[str]:
        """Split unbroken text into fixed character windows with overlap."""
        stride = self.chunk_size_chars - self.chunk_overlap_chars
        slices: list[str] = []
        start = 0
        total = len(text)
        while start < total:
            end = min(start + self.chunk_size_chars, total)
            piece = text[start:end].strip()
            if piece:
                slices.append(piece)
            if end >= total:
                break
            start += stride
        return slices

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        """Merge small ordered pieces up to chunk_size_chars with trailing char overlap."""
        if not pieces:
            return []

        chunks: list[str] = []
        current = ""

        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue

            if not current:
                current = cleaned
                continue

            # Prefer single space joiner between merged pieces; fall back to double newline
            # only isn't needed here since max length is exact.
            candidate = f"{current} {cleaned}"
            if len(candidate) <= self.chunk_size_chars:
                current = candidate
                continue

            chunks.append(current)

            if self.chunk_overlap_chars > 0:
                overlap_tail = current[-self.chunk_overlap_chars :].lstrip()
                merged = f"{overlap_tail} {cleaned}".strip() if overlap_tail else cleaned
                if len(merged) <= self.chunk_size_chars:
                    current = merged
                else:
                    current = cleaned
            else:
                current = cleaned

        if current and (not chunks or current != chunks[-1]):
            chunks.append(current)

        # Deduplicate any accidental consecutive repeats produced by boundary overlap.
        deduped: list[str] = []
        for chunk in chunks:
            if not chunk:
                continue
            if not deduped or chunk != deduped[-1]:
                deduped.append(chunk)
        return deduped

    def split_text(self, text: str) -> list[str]:
        """Split a single source unit's text into deterministic recursive-character chunks."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size_chars:
            return [cleaned]

        # If text has paragraph boundaries, chunk per paragraph list so exact joiners
        # (`\n\n`) stay preserved when whole paragraphs fit together.
        pieces = self._split_recursive(cleaned, 0)
        return self._merge_with_overlap(pieces)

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

                token_count = self._measure_token_count(cleaned_chunk)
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
                    "char_count": len(cleaned_chunk),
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
