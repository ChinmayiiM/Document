"""Unit tests for Phase 10 evaluation models, metrics, statistics, loader, and reporting."""

import json
import uuid
from pathlib import Path

import pytest

from app.core.config import Settings
from app.evaluation.dataset_loader import EvaluationDatasetError, load_evaluation_dataset
from app.evaluation.metrics import (
    EvaluatedChunkRef,
    aggregate_latency_stats,
    compute_evidence_overlap_ratio,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    match_evidence_spans,
)
from app.evaluation.models import (
    EvaluationDataset,
    EvaluationEvidenceSpan,
)
from app.evaluation.reporting import write_evaluation_reports
from app.evaluation.retrieval import InMemoryVectorIndex
from app.evaluation.runner import run_evaluation
from app.evaluation.statistics import compute_chunk_statistics
from app.services.chunking.base import GeneratedChunk
from tests.integration.test_indexing_pipeline import DeterministicMockEmbeddingProvider
from tests.unit.test_chunking_service import DeterministicWordTokenizer


def test_precision_recall_mrr_and_edge_cases() -> None:
    assert compute_precision_at_k(2, 5) == pytest.approx(0.4)
    # Fixed denominator K even when fewer than K results are returned
    assert compute_precision_at_k(1, 5) == pytest.approx(0.2)
    assert compute_precision_at_k(0, 5) == 0.0
    assert compute_precision_at_k(2, 0) == 0.0

    # Recall deduplicates unique evidence spans
    assert compute_recall_at_k(1, 2) == pytest.approx(0.5)
    assert compute_recall_at_k(2, 2) == pytest.approx(1.0)
    assert compute_recall_at_k(0, 0) == 0.0

    # MRR
    assert compute_reciprocal_rank(1) == 1.0
    assert compute_reciprocal_rank(2) == pytest.approx(0.5)
    assert compute_reciprocal_rank(4) == pytest.approx(0.25)
    assert compute_reciprocal_rank(None) == 0.0
    assert compute_reciprocal_rank(0) == 0.0


def test_evidence_overlap_character_offsets_and_text_fallback() -> None:
    chunk = EvaluatedChunkRef(
        chunk_id="c1",
        doc_id="doc_a",
        chunk_index=0,
        content="Full refunds are allowed within 30 calendar days of purchase.",
        source_page_number=1,
        source_locator="page:1",
        char_start=0,
        char_end=61,
    )
    # Exact char overlap
    span_char = EvaluationEvidenceSpan(
        evidence_id="e1",
        doc_id="doc_a",
        page_number=1,
        char_start=10,
        char_end=50,
    )
    assert compute_evidence_overlap_ratio(chunk, span_char) == pytest.approx(1.0)

    # Partial char overlap (20/40 = 0.5)
    span_partial = EvaluationEvidenceSpan(
        evidence_id="e2",
        doc_id="doc_a",
        page_number=1,
        char_start=41,
        char_end=81,
    )
    assert compute_evidence_overlap_ratio(chunk, span_partial) == pytest.approx(0.5)

    # Wrong doc_id -> 0.0
    span_wrong_doc = EvaluationEvidenceSpan(
        evidence_id="e3",
        doc_id="doc_b",
        page_number=1,
        text="Full refunds are allowed",
    )
    assert compute_evidence_overlap_ratio(chunk, span_wrong_doc) == 0.0

    # Wrong page_number -> 0.0
    span_wrong_page = EvaluationEvidenceSpan(
        evidence_id="e4",
        doc_id="doc_a",
        page_number=2,
        text="Full refunds are allowed",
    )
    assert compute_evidence_overlap_ratio(chunk, span_wrong_page) == 0.0

    # Text fallback substring match
    chunk_no_offsets = EvaluatedChunkRef(
        chunk_id="c2",
        doc_id="doc_a",
        chunk_index=0,
        content="Full refunds are allowed within 30 calendar days.",
        source_page_number=1,
        source_locator="page:1",
        char_start=None,
        char_end=None,
    )
    span_text = EvaluationEvidenceSpan(
        evidence_id="e5",
        doc_id="doc_a",
        page_number=1,
        text="within 30 calendar days",
    )
    assert match_evidence_spans(chunk_no_offsets, [span_text]) == ["e5"]


def test_ground_truth_validation_rejects_fabricated_pages_and_bad_refs() -> None:
    # DOCX must not specify page_number
    with pytest.raises(ValueError, match="page_number"):
        EvaluationDataset(
            dataset_name="bad",
            dataset_version="1.0",
            documents=[
                {
                    "doc_id": "d1",
                    "filename": "a.docx",
                    "file_extension": ".docx",
                    "units": [
                        {
                            "unit_index": 1,
                            "source_page_number": 1,
                            "source_locator": "section:1",
                            "text": "hello",
                        }
                    ],
                }
            ],
            questions=[
                {
                    "question_id": "q1",
                    "query": "hi?",
                    "evidence_spans": [{"evidence_id": "e1", "doc_id": "d1", "text": "hello"}],
                }
            ],
        )

    # Unknown doc_id in evidence span rejected
    with pytest.raises(ValueError, match="unknown doc_id"):
        EvaluationDataset(
            dataset_name="bad2",
            dataset_version="1.0",
            documents=[
                {
                    "doc_id": "d1",
                    "filename": "a.txt",
                    "file_extension": ".txt",
                    "units": [{"unit_index": 1, "source_locator": "lines:1-1", "text": "hello"}],
                }
            ],
            questions=[
                {
                    "question_id": "q1",
                    "query": "hi?",
                    "evidence_spans": [{"evidence_id": "e1", "doc_id": "missing", "text": "hello"}],
                }
            ],
        )


def test_dataset_loader_reads_sample_v1_and_handles_missing_file(tmp_path: Path) -> None:
    sample_path = Path("evaluation_datasets/sample_v1.json")
    corpus = load_evaluation_dataset(sample_path)
    assert corpus.dataset.dataset_name == "sample_chunking_eval"
    assert corpus.dataset.is_sample_dataset is True
    assert len(corpus.units) == 4
    assert len(corpus.dataset.questions) == 4

    with pytest.raises(EvaluationDatasetError, match="not found"):
        load_evaluation_dataset(tmp_path / "does_not_exist.json")


def test_chunk_statistics_and_locator_coverage() -> None:
    doc_id = uuid.uuid4()
    c0 = GeneratedChunk(
        document_id=doc_id,
        page_id=uuid.uuid4(),
        chunk_index=0,
        page_start=1,
        page_end=1,
        source_page_number=1,
        source_locator="page:1",
        section_title=None,
        content="Alpha Beta Gamma",
        token_count=3,
        char_start=0,
        char_end=16,
        strategy_name="token",
    )
    c1 = GeneratedChunk(
        document_id=doc_id,
        page_id=c0.page_id,
        chunk_index=1,
        page_start=1,
        page_end=1,
        source_page_number=1,
        source_locator="page:1",
        section_title=None,
        content="Gamma Delta",
        token_count=2,
        char_start=11,
        char_end=22,
        strategy_name="token",
    )
    c2 = GeneratedChunk(
        document_id=doc_id,
        page_id=None,
        chunk_index=2,
        page_start=None,
        page_end=None,
        source_page_number=None,
        source_locator="none",
        section_title=None,
        content="Missing locator text",
        token_count=3,
        char_start=None,
        char_end=None,
        strategy_name="token",
    )

    stats = compute_chunk_statistics(
        strategy_name="token",
        chunks=[c0, c1, c2],
        total_source_chars=42,
        doc_id_by_uuid={str(doc_id): "doc_1"},
    )
    assert stats.total_chunks == 3
    assert stats.chunks_per_document == {"doc_1": 3}
    assert stats.overlap_pair_count == 1
    assert stats.avg_overlap_chars == 5.0  # "Gamma"
    assert stats.valid_locator_count == 2
    assert stats.missing_or_invalid_locator_count == 1
    assert stats.valid_locator_pct == pytest.approx(66.67, abs=0.01)


def test_latency_aggregation_and_deterministic_ordering() -> None:
    p50, p95, mean = aggregate_latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert p50 == 3.0
    assert p95 == pytest.approx(4.8)
    assert mean == 3.0
    assert aggregate_latency_stats([]) == (0.0, 0.0, 0.0)

    # Tied similarities break deterministically by chunk_index asc
    doc_id = uuid.uuid4()
    c_high = GeneratedChunk(
        document_id=doc_id,
        page_id=None,
        chunk_index=2,
        page_start=1,
        page_end=1,
        source_page_number=1,
        source_locator="page:1",
        section_title=None,
        content="Two",
        token_count=1,
        char_start=0,
        char_end=3,
        strategy_name="token",
    )
    c_low = GeneratedChunk(
        document_id=doc_id,
        page_id=None,
        chunk_index=0,
        page_start=1,
        page_end=1,
        source_page_number=1,
        source_locator="page:1",
        section_title=None,
        content="Zero",
        token_count=1,
        char_start=0,
        char_end=4,
        strategy_name="token",
    )
    idx = InMemoryVectorIndex(
        chunks=[c_high, c_low],
        vectors=[[1.0, 0.0], [1.0, 0.0]],
        logical_id_by_doc_uuid={str(doc_id): "d1"},
    )
    hits = idx.search(query_vector=[1.0, 0.0], top_k=2, min_similarity=0.0)
    assert [h.chunk.chunk_index for h in hits] == [0, 2]


def test_report_serialization_outputs_all_four_files(tmp_path: Path) -> None:
    corpus = load_evaluation_dataset(Path("evaluation_datasets/sample_v1.json"))
    settings = Settings(
        _env_file=None,
        chunk_size_tokens=20,
        chunk_overlap_tokens=4,
        recursive_chunk_size_chars=120,
        recursive_chunk_overlap_chars=20,
    )
    report = run_evaluation(
        corpus=corpus,
        settings=settings,
        strategies="both",
        embedding_provider=DeterministicMockEmbeddingProvider(expected_dimension=384),
        tokenizer=DeterministicWordTokenizer(),
        top_k=3,
        min_similarity=0.0,
        warmup_runs=1,
        repetitions=2,
    )
    paths = write_evaluation_reports(report, tmp_path)
    for key, p in paths.items():
        assert p.is_file(), f"Missing report file for {key}"

    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert set(summary["results"].keys()) == {"token", "recursive_character"}
    md = paths["comparison_markdown"].read_text(encoding="utf-8")
    assert "## Side-by-Side Comparison" in md
    assert "sample_chunking_eval" in md
    assert "not the Phase 11 50-page corpus" in md
