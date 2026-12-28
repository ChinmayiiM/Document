"""Comprehensive unit tests for Gemini citation generation, validation, and diagnostics."""

import json
import logging
import uuid

import pytest

from app.core.exceptions import LLMGenerationError
from app.services.generation.citation_validator import CitationValidator
from app.services.generation.context_assembler import ContextAssembler
from app.services.generation.prompt_builder import build_grounded_prompts
from app.services.retrieval.retrieval_service import RetrievedChunk


def _chunk(
    *,
    chunk_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    filename: str = "Unit-IV healthcare.pdf",
    chunk_index: int = 0,
    text: str = "Healthcare analytics uses electronic health records to improve patient outcomes.",
    similarity: float = 0.87,
    source_page_number: int | None = 2,
    source_locator: str | None = "page:2",
    section_title: str | None = "Analytics Overview",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        filename=filename,
        chunk_index=chunk_index,
        text=text,
        similarity=similarity,
        token_count=max(1, len(text.split())),
        source_page_number=source_page_number,
        source_locator=source_locator,
        section_title=section_title,
        char_start=0,
        char_end=len(text),
        metadata={"source_type": "pdf" if source_page_number is not None else "docx"},
    )


def _valid_cit(source_id: str, chunk: RetrievedChunk, excerpt: str | None = None) -> dict:
    return {
        "source_id": source_id,
        "document_id": str(chunk.document_id),
        "chunk_id": str(chunk.chunk_id),
        "source_page_number": chunk.source_page_number,
        "source_locator": chunk.source_locator,
        "excerpt": excerpt,
    }


def test_1_all_valid_citations() -> None:
    c1 = _chunk(chunk_index=0, source_page_number=1, source_locator="page:1", text="Fact A.")
    c2 = _chunk(chunk_index=1, source_page_number=2, source_locator="page:2", text="Fact B.")
    ctx = ContextAssembler().assemble([c1, c2])
    raw = json.dumps(
        {
            "answer": "Fact A [S1] and Fact B [S2].",
            "sufficient_evidence": True,
            "citations": [_valid_cit("S1", c1, "Fact A."), _valid_cit("S2", c2, "Fact B.")],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is True
    assert [c.source_id for c in out.validated_citations] == ["S1", "S2"]
    assert out.rejected_citations == []
    assert "[S1]" in out.answer and "[S2]" in out.answer


def test_2_one_valid_and_one_invalid_preserves_valid(caplog: pytest.LogCaptureFixture) -> None:
    c1 = _chunk(chunk_index=0, source_page_number=2, source_locator="page:2", text="Valid fact.")
    c2 = _chunk(
        chunk_index=1,
        source_page_number=5,
        source_locator="page:5",
        text="CONFIDENTIAL_PASSAGE_TEXT_DO_NOT_LOG",
    )
    ctx = ContextAssembler().assemble([c1, c2])
    bad = _valid_cit("S1", c1, "paraphrased excerpt not in source text")
    good = _valid_cit("S2", c2, "CONFIDENTIAL_PASSAGE_TEXT_DO_NOT_LOG")
    raw = json.dumps(
        {
            "answer": "Claim one [S1] and claim two [S2].",
            "sufficient_evidence": True,
            "citations": [bad, good],
        }
    )
    with caplog.at_level(logging.INFO):
        out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is True
    assert [c.source_id for c in out.validated_citations] == ["S2"]
    assert len(out.rejected_citations) == 1
    assert out.rejected_citations[0].failure_category == "excerpt_mismatch"
    assert "[S2]" in out.answer
    assert "[S1]" not in out.answer
    # Safe diagnostics check: category & source_id logged, raw passage/excerpt NEVER logged.
    assert "excerpt_mismatch" in caplog.text
    assert "CONFIDENTIAL_PASSAGE_TEXT_DO_NOT_LOG" not in caplog.text
    assert "paraphrased excerpt not in source text" not in caplog.text


def test_3_unknown_source_id_rejected() -> None:
    c1 = _chunk()
    ctx = ContextAssembler().assemble([c1])
    raw = json.dumps(
        {
            "answer": "Claim [S9].",
            "sufficient_evidence": True,
            "citations": [_valid_cit("S9", c1)],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is False
    assert out.validated_citations == []
    assert len(out.rejected_citations) == 1
    assert out.rejected_citations[0].failure_category == "unknown_source_id"
    assert "[S9]" not in out.answer


def test_4_wrong_document_id_rejected() -> None:
    c1 = _chunk()
    ctx = ContextAssembler().assemble([c1])
    cit = _valid_cit("S1", c1)
    cit["document_id"] = str(uuid.uuid4())
    raw = json.dumps(
        {"answer": "Claim [S1].", "sufficient_evidence": True, "citations": [cit]}
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is False
    assert out.validated_citations == []
    assert out.rejected_citations[0].failure_category == "document_id_mismatch"


def test_5_wrong_chunk_id_rejected() -> None:
    c1 = _chunk()
    ctx = ContextAssembler().assemble([c1])
    cit = _valid_cit("S1", c1)
    cit["chunk_id"] = str(uuid.uuid4())
    raw = json.dumps(
        {"answer": "Claim [S1].", "sufficient_evidence": True, "citations": [cit]}
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is False
    assert out.validated_citations == []
    assert out.rejected_citations[0].failure_category == "unknown_chunk_id"


def test_6_wrong_page_and_source_locator_rejected() -> None:
    c1 = _chunk(source_page_number=2, source_locator="page:2")
    c2 = _chunk(source_page_number=None, source_locator="section:1:paragraphs:0-1")
    ctx = ContextAssembler().assemble([c1, c2])
    bad_page = _valid_cit("S1", c1)
    bad_page["source_page_number"] = 99
    bad_loc = _valid_cit("S2", c2)
    bad_loc["source_locator"] = "section:9:paragraphs:0-1"
    raw = json.dumps(
        {
            "answer": "Claim A [S1] and B [S2].",
            "sufficient_evidence": True,
            "citations": [bad_page, bad_loc],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is False
    assert out.validated_citations == []
    assert [r.failure_category for r in out.rejected_citations] == [
        "page_number_mismatch",
        "locator_mismatch",
    ]


def test_7_missing_citation_metadata_rejected() -> None:
    c1 = _chunk(source_page_number=3, source_locator="page:3")
    ctx = ContextAssembler().assemble([c1])
    missing_sid = _valid_cit("S1", c1)
    missing_sid["source_id"] = "   "
    missing_doc = _valid_cit("S1", c1)
    missing_doc["document_id"] = None
    missing_chunk = _valid_cit("S1", c1)
    missing_chunk["chunk_id"] = ""
    missing_page = _valid_cit("S1", c1)
    missing_page["source_page_number"] = None
    missing_loc = _valid_cit("S1", c1)
    missing_loc["source_locator"] = None
    raw = json.dumps(
        {
            "answer": "Claim [S1].",
            "sufficient_evidence": True,
            "citations": [missing_sid, missing_doc, missing_chunk, missing_page, missing_loc],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is False
    assert out.validated_citations == []
    assert [r.failure_category for r in out.rejected_citations] == [
        "missing_source_id",
        "missing_document_id",
        "missing_chunk_id",
        "missing_page_number",
        "missing_locator",
    ]


def test_8_duplicate_citation_deduplicated_without_false_rejection() -> None:
    c1 = _chunk(text="Duplicate fact.")
    ctx = ContextAssembler().assemble([c1])
    raw = json.dumps(
        {
            "answer": "Duplicate fact [S1].",
            "sufficient_evidence": True,
            "citations": [_valid_cit("S1", c1, "Duplicate fact."), _valid_cit("S1", c1)],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is True
    assert len(out.validated_citations) == 1
    assert out.rejected_citations == []


def test_9_unsupported_claim_with_no_citation_downgraded() -> None:
    c1 = _chunk()
    ctx = ContextAssembler().assemble([c1])
    raw = json.dumps(
        {
            "answer": "Unverified claim with no source citations.",
            "sufficient_evidence": True,
            "citations": [],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is False
    assert out.validated_citations == []
    assert out.insufficient_evidence_reason is not None


def test_10_insufficient_evidence_clears_citations_and_markers() -> None:
    c1 = _chunk()
    ctx = ContextAssembler().assemble([c1])
    raw = json.dumps(
        {
            "answer": "Insufficient evidence in documents [S1].",
            "sufficient_evidence": False,
            "insufficient_evidence_reason": "Not found in text.",
            "citations": [_valid_cit("S1", c1)],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is False
    assert out.validated_citations == []
    assert "[S1]" not in out.answer


def test_11_conversation_history_old_citation_rejected_and_prompt_guards() -> None:
    c1 = _chunk(chunk_index=0, source_page_number=1, source_locator="page:1", text="Current text.")
    ctx = ContextAssembler().assemble([c1])
    history = "Assistant: Earlier answer cited [S5] from a previous turn."
    sys_prompt, usr_prompt = build_grounded_prompts(
        question="Follow-up question?",
        assembled_context=ctx,
        conversation_history=history,
    )
    assert "PRIOR CONVERSATION HISTORY" in usr_prompt
    assert "ALLOWED SOURCE IDS FOR THIS REQUEST: S1" in usr_prompt
    assert "NEVER cite, reference, or copy source IDs" in sys_prompt

    # Model hallucinates [S5] from history alongside valid [S1].
    stale_from_history = _valid_cit("S5", c1)
    stale_from_history["chunk_id"] = str(uuid.uuid4())
    raw = json.dumps(
        {
            "answer": "Current text [S1] and old claim [S5].",
            "sufficient_evidence": True,
            "citations": [_valid_cit("S1", c1, "Current text."), stale_from_history],
        }
    )
    out = CitationValidator().validate(raw_text=raw, assembled_context=ctx)
    assert out.sufficient_evidence is True
    assert [c.source_id for c in out.validated_citations] == ["S1"]
    assert len(out.rejected_citations) == 1
    assert out.rejected_citations[0].failure_category == "unknown_source_id"
    assert "[S1]" in out.answer
    assert "[S5]" not in out.answer


def test_12_malformed_citation_entries_and_payloads() -> None:
    c1 = _chunk(text="Valid text.")
    ctx = ContextAssembler().assemble([c1])
    validator = CitationValidator()

    # Non-dict citation entry rejected while valid citation survives.
    raw_mixed = json.dumps(
        {
            "answer": "Valid text [S1].",
            "sufficient_evidence": True,
            "citations": ["not-an-object", 123, _valid_cit("S1", c1, "Valid text.")],
        }
    )
    out = validator.validate(raw_text=raw_mixed, assembled_context=ctx)
    assert out.sufficient_evidence is True
    assert [c.source_id for c in out.validated_citations] == ["S1"]
    assert [r.failure_category for r in out.rejected_citations] == [
        "malformed_entry",
        "malformed_entry",
    ]

    # Non-list citations field raises LLMGenerationError.
    with pytest.raises(LLMGenerationError, match="non-list citations"):
        validator.validate(
            raw_text='{"answer": "ok", "sufficient_evidence": true, "citations": "bad"}',
            assembled_context=ctx,
        )

    # Malformed JSON raises LLMGenerationError.
    with pytest.raises(LLMGenerationError, match="malformed JSON"):
        validator.validate(raw_text="{bad json", assembled_context=ctx)
