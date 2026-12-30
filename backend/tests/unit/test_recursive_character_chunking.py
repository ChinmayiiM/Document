"""Unit tests for recursive character chunking strategy and strategy factory."""

import uuid

import pytest

from app.core.config import Settings
from app.core.exceptions import ChunkingError
from app.services.chunking import (
    ChunkingService,
    ChunkingStrategyName,
    ChunkSourceUnit,
    RecursiveCharacterChunkingStrategy,
    get_chunking_strategy,
)
from tests.unit.test_chunking_service import DeterministicWordTokenizer


def _unit(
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


def test_short_document_single_chunk_with_strategy_metadata() -> None:
    strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=200, chunk_overlap_chars=30)
    unit = _unit("Short policy statement for citation verification.")
    chunks = strategy.chunk_source_units([unit])

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content == unit.text
    assert chunks[0].strategy_name == ChunkingStrategyName.RECURSIVE_CHARACTER.value
    assert chunks[0].metadata["chunking_strategy"] == "recursive_character"
    assert chunks[0].metadata["chunking_config"]["chunk_size_chars"] == 200
    assert chunks[0].metadata["chunking_config"]["chunk_overlap_chars"] == 30
    assert chunks[0].document_id == unit.document_id
    assert chunks[0].char_start == 0
    assert chunks[0].char_end == len(unit.text)


def test_long_document_enforces_max_size_and_overlap() -> None:
    strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=80, chunk_overlap_chars=15)
    paragraphs = [
        f"Paragraph {i} gives grounded evidence #{i}."
        for i in range(6)
    ]
    unit = _unit("\n\n".join(paragraphs))
    chunks = strategy.chunk_source_units([unit])

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert 1 <= len(chunk.content) <= 80
        assert chunk.token_count >= 1
    # Verify non-empty overlap between adjacent chunks
    assert chunks[0].content[-12:] in chunks[1].content


def test_prefers_paragraph_and_sentence_boundaries() -> None:
    p1 = "Alpha paragraph one."
    p2 = "Beta paragraph two."
    p3 = "Gamma paragraph three."
    strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=45, chunk_overlap_chars=0)
    chunks = strategy.chunk_source_units([_unit(f"{p1}\n\n{p2}\n\n{p3}")])

    assert len(chunks) == 2
    assert p1 in chunks[0].content and p2 in chunks[0].content
    assert chunks[1].content == p3

    # Long single paragraph falls back to sentence boundaries
    sentences = "First sentence is here. Second sentence is here. Third sentence is here."
    s_strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=50, chunk_overlap_chars=0)
    s_chunks = s_strategy.chunk_source_units([_unit(sentences)])
    assert len(s_chunks) == 2
    assert all(len(c.content) <= 50 for c in s_chunks)
    assert s_chunks[0].content.endswith(".")


def test_empty_input_and_whitespace_produce_no_chunks() -> None:
    strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=100, chunk_overlap_chars=10)
    assert strategy.chunk_source_units([_unit(""), _unit("   \n\t\n  ")]) == []


def test_unicode_text_preserved() -> None:
    strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=100, chunk_overlap_chars=15)
    text = "Café résumé naïve — 日本語 テスト — ಕನ್ನಡ ಪಠ್ಯ ✓"
    chunks = strategy.chunk_source_units([_unit(text)])
    assert len(chunks) == 1
    assert chunks[0].content == text


def test_large_unbroken_text_splits_deterministically_with_overlap() -> None:
    strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=25, chunk_overlap_chars=5)
    unbroken = "".join(chr(ord("A") + (i % 26)) for i in range(80))
    chunks_a = strategy.chunk_source_units([_unit(unbroken)])
    chunks_b = strategy.chunk_source_units([_unit(unbroken)])

    assert len(chunks_a) == 4
    assert all(1 <= len(c.content) <= 25 for c in chunks_a)
    assert [c.content for c in chunks_a] == [c.content for c in chunks_b]
    assert chunks_a[0].content[-5:] == chunks_a[1].content[:5]


def test_pdf_page_boundaries_and_docx_txt_null_pages_preserved() -> None:
    strategy = RecursiveCharacterChunkingStrategy(chunk_size_chars=200, chunk_overlap_chars=20)
    doc_id = uuid.uuid4()

    # Pass out of order to prove deterministic ordering by unit_index
    pdf_u2 = _unit(
        "Page two text.",
        doc_id=doc_id,
        unit_index=2,
        source_page_number=2,
        source_locator="page:2",
    )
    pdf_u1 = _unit(
        "Page one text.",
        doc_id=doc_id,
        unit_index=1,
        source_page_number=1,
        source_locator="page:1",
    )
    pdf_chunks = strategy.chunk_source_units([pdf_u2, pdf_u1])
    assert len(pdf_chunks) == 2
    assert (pdf_chunks[0].page_start, pdf_chunks[0].page_end, pdf_chunks[0].source_locator) == (
        1,
        1,
        "page:1",
    )
    assert (pdf_chunks[1].page_start, pdf_chunks[1].page_end, pdf_chunks[1].source_locator) == (
        2,
        2,
        "page:2",
    )

    docx_unit = _unit(
        "DOCX section content.",
        source_page_number=None,
        source_locator="section:1:paragraphs:0-2",
        section_title="Overview",
        extraction_method="python-docx",
    )
    docx_chunks = strategy.chunk_source_units([docx_unit])
    assert docx_chunks[0].source_page_number is None
    assert docx_chunks[0].page_start is None
    assert docx_chunks[0].page_end is None
    assert docx_chunks[0].source_locator == "section:1:paragraphs:0-2"
    assert docx_chunks[0].section_title == "Overview"

    txt_unit = _unit(
        "TXT line content.",
        source_page_number=None,
        source_locator="lines:1-1",
        extraction_method="plain-text",
    )
    txt_chunks = strategy.chunk_source_units([txt_unit])
    assert txt_chunks[0].source_page_number is None
    assert txt_chunks[0].source_locator == "lines:1-1"


def test_recursive_strategy_accepts_optional_tokenizer_for_token_counts() -> None:
    tok = DeterministicWordTokenizer()
    strategy = RecursiveCharacterChunkingStrategy(
        chunk_size_chars=120,
        chunk_overlap_chars=10,
        tokenizer=tok,
    )
    unit = _unit("One two three four five six.")
    chunks = strategy.chunk_source_units([unit])
    assert len(chunks) == 1
    assert chunks[0].token_count == 6
    assert chunks[0].metadata["chunking_config"]["tokenizer"] == tok.name


def test_invalid_recursive_configuration_rejected() -> None:
    with pytest.raises(ChunkingError):
        RecursiveCharacterChunkingStrategy(chunk_size_chars=0, chunk_overlap_chars=0)
    with pytest.raises(ChunkingError):
        RecursiveCharacterChunkingStrategy(chunk_size_chars=50, chunk_overlap_chars=50)
    with pytest.raises(ChunkingError):
        RecursiveCharacterChunkingStrategy(chunk_size_chars=50, chunk_overlap_chars=-1)
    with pytest.raises(ChunkingError):
        RecursiveCharacterChunkingStrategy(
            chunk_size_chars=50,
            chunk_overlap_chars=10,
            separators=(),
        )


def test_chunking_factory_selects_both_strategies_and_rejects_unknown() -> None:
    tok = DeterministicWordTokenizer()
    default_settings = Settings(_env_file=None)
    token_strategy = get_chunking_strategy(default_settings, tokenizer=tok)
    assert isinstance(token_strategy, ChunkingService)
    assert token_strategy.strategy_name == "token"

    rec_settings = Settings(
        _env_file=None,
        chunking_strategy="recursive_character",
        recursive_chunk_size_chars=240,
        recursive_chunk_overlap_chars=40,
    )
    rec_strategy = get_chunking_strategy(rec_settings, tokenizer=tok)
    assert isinstance(rec_strategy, RecursiveCharacterChunkingStrategy)
    assert rec_strategy.strategy_name == "recursive_character"
    assert rec_strategy.chunk_size_chars == 240
    assert rec_strategy.chunk_overlap_chars == 40

    with pytest.raises(ChunkingError, match="Unsupported chunking strategy"):
        get_chunking_strategy(default_settings, strategy="unknown_strategy", tokenizer=tok)
