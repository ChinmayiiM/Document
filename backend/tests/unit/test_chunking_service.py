"""Unit tests for token-aware, source-preserving ChunkingService."""

import uuid

import pytest

from app.core.exceptions import ChunkingError
from app.services.chunking.chunking_service import ChunkingService, ChunkSourceUnit


class DeterministicWordTokenizer:
    """Fast, offline deterministic word-level tokenizer implementing TokenizerProtocol."""

    def __init__(self) -> None:
        self._str_to_id: dict[str, int] = {}
        self._id_to_str: dict[int, str] = {}

    @property
    def name(self) -> str:
        return "deterministic-word-tokenizer"

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for token in text.split():
            tok_id = self._str_to_id.get(token)
            if tok_id is None:
                tok_id = len(self._str_to_id) + 1
                self._str_to_id[token] = tok_id
                self._id_to_str[tok_id] = token
            ids.append(tok_id)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self._id_to_str[tid] for tid in token_ids if tid in self._id_to_str)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


def _make_unit(
    text: str,
    *,
    doc_id: uuid.UUID | None = None,
    unit_index: int = 1,
    source_page_number: int | None = 1,
    source_locator: str | None = "page:1",
    section_title: str | None = None,
    extraction_method: str = "pymupdf",
) -> ChunkSourceUnit:
    return ChunkSourceUnit(
        document_id=doc_id or uuid.uuid4(),
        page_id=uuid.uuid4(),
        unit_index=unit_index,
        source_page_number=source_page_number,
        source_locator=source_locator,
        section_title=section_title,
        text=text,
        extraction_method=extraction_method,
    )


def test_chunk_smaller_than_limit_produces_single_chunk() -> None:
    """Text within chunk_size_tokens produces exactly one chunk with accurate token count."""
    tokenizer = DeterministicWordTokenizer()
    service = ChunkingService(tokenizer=tokenizer, chunk_size_tokens=20, chunk_overlap_tokens=5)
    unit = _make_unit("Retrieval Augmented Generation grounds answers in cited evidence.")

    chunks = service.chunk_source_units([unit])

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content == unit.text
    assert chunks[0].token_count == tokenizer.count_tokens(unit.text)
    assert chunks[0].char_start == 0
    assert chunks[0].char_end == len(unit.text)


def test_chunk_larger_than_limit_with_overlap_and_exact_token_counts() -> None:
    """Long multi-paragraph text splits into overlapping chunks respecting chunk_size_tokens."""
    tokenizer = DeterministicWordTokenizer()
    service = ChunkingService(tokenizer=tokenizer, chunk_size_tokens=10, chunk_overlap_tokens=3)

    paragraphs = [
        " ".join(f"p{p}_w{w}" for w in range(4))
        for p in range(6)
    ]
    text = "\n\n".join(paragraphs)
    unit = _make_unit(text)

    chunks = service.chunk_source_units([unit])

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.token_count == tokenizer.count_tokens(chunk.content)
        assert 1 <= chunk.token_count <= 10

    # Verify consecutive chunks share overlapping tokens
    tokens_0 = set(chunks[0].content.split())
    tokens_1 = set(chunks[1].content.split())
    assert len(tokens_0.intersection(tokens_1)) > 0


def test_paragraph_boundaries_preserved_when_splitting() -> None:
    """Short paragraphs remain intact inside chunks rather than being cut mid-paragraph."""
    tokenizer = DeterministicWordTokenizer()
    service = ChunkingService(tokenizer=tokenizer, chunk_size_tokens=12, chunk_overlap_tokens=0)

    p1 = "Alpha one two three four."
    p2 = "Beta one two three four."
    p3 = "Gamma one two three four."
    unit = _make_unit(f"{p1}\n\n{p2}\n\n{p3}")

    chunks = service.chunk_source_units([unit])

    assert len(chunks) == 2
    assert p1 in chunks[0].content
    assert p2 in chunks[0].content
    assert chunks[1].content == p3


def test_very_long_single_paragraph_splits_cleanly_by_token_window() -> None:
    """A single paragraph exceeding chunk_size_tokens splits deterministically with overlap."""
    tokenizer = DeterministicWordTokenizer()
    service = ChunkingService(tokenizer=tokenizer, chunk_size_tokens=8, chunk_overlap_tokens=2)

    long_para = " ".join(f"token{i}" for i in range(25))
    chunks = service.chunk_source_units([_make_unit(long_para)])

    assert len(chunks) >= 4
    assert all(c.token_count <= 8 for c in chunks)
    assert "token0" in chunks[0].content
    assert "token24" in chunks[-1].content
    # Overlap check between chunk 0 and chunk 1
    assert set(chunks[0].content.split()) & set(chunks[1].content.split())


def test_unicode_text_and_empty_whitespace_handling() -> None:
    """Unicode text chunks safely and empty/whitespace units produce zero chunks."""
    tokenizer = DeterministicWordTokenizer()
    service = ChunkingService(tokenizer=tokenizer, chunk_size_tokens=20, chunk_overlap_tokens=4)

    empty_units = [_make_unit(""), _make_unit("   \n\n\t  ")]
    assert service.chunk_source_units(empty_units) == []

    unicode_text = "Café résumé naïve — 日本語 テスト — ಕನ್ನಡ ಪಠ್ಯ ✓"
    chunks = service.chunk_source_units([_make_unit(unicode_text)])
    assert len(chunks) == 1
    assert chunks[0].content == unicode_text
    assert chunks[0].token_count == tokenizer.count_tokens(unicode_text)


def test_pdf_page_boundaries_not_merged_and_deterministic_ordering() -> None:
    """Separate PDF pages are never merged into a single chunk and ordering is deterministic."""
    tokenizer = DeterministicWordTokenizer()
    service = ChunkingService(tokenizer=tokenizer, chunk_size_tokens=100, chunk_overlap_tokens=10)
    doc_id = uuid.uuid4()

    # Pass out of order intentionally to verify deterministic sorting by unit_index
    u2 = _make_unit(
        "Second page text.",
        doc_id=doc_id,
        unit_index=2,
        source_page_number=2,
        source_locator="page:2",
    )
    u1 = _make_unit(
        "First page text.",
        doc_id=doc_id,
        unit_index=1,
        source_page_number=1,
        source_locator="page:1",
    )

    chunks = service.chunk_source_units([u2, u1])

    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 1
    assert chunks[0].source_page_number == 1
    assert chunks[0].source_locator == "page:1"
    assert chunks[0].page_id == u1.page_id
    assert chunks[1].chunk_index == 1
    assert chunks[1].page_start == 2
    assert chunks[1].page_end == 2
    assert chunks[1].source_page_number == 2
    assert chunks[1].source_locator == "page:2"
    assert chunks[1].page_id == u2.page_id


def test_docx_and_txt_locators_preserve_null_page_numbers() -> None:
    """DOCX and TXT chunks keep source_page_number=None and preserve exact locators."""
    tokenizer = DeterministicWordTokenizer()
    service = ChunkingService(tokenizer=tokenizer, chunk_size_tokens=100, chunk_overlap_tokens=10)

    docx_unit = _make_unit(
        "Section content with table details.",
        unit_index=1,
        source_page_number=None,
        source_locator="section:1:paragraphs:0-2:table:0",
        section_title="Architecture",
        extraction_method="python-docx",
    )
    txt_unit = _make_unit(
        "Line 1\nLine 2\nLine 3",
        unit_index=1,
        source_page_number=None,
        source_locator="lines:1-3",
        section_title=None,
        extraction_method="plain-text",
    )

    docx_chunks = service.chunk_source_units([docx_unit])
    assert len(docx_chunks) == 1
    assert docx_chunks[0].page_start is None
    assert docx_chunks[0].page_end is None
    assert docx_chunks[0].source_page_number is None
    assert docx_chunks[0].source_locator == "section:1:paragraphs:0-2:table:0"
    assert docx_chunks[0].section_title == "Architecture"

    txt_chunks = service.chunk_source_units([txt_unit])
    assert len(txt_chunks) == 1
    assert txt_chunks[0].page_start is None
    assert txt_chunks[0].page_end is None
    assert txt_chunks[0].source_page_number is None
    assert txt_chunks[0].source_locator == "lines:1-3"


def test_invalid_chunking_configuration_rejected() -> None:
    """Overlap >= chunk_size raises ChunkingError."""
    tokenizer = DeterministicWordTokenizer()
    with pytest.raises(ChunkingError):
        ChunkingService(tokenizer=tokenizer, chunk_size_tokens=10, chunk_overlap_tokens=10)
