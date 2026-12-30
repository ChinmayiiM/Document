"""Deterministic evidence overlap matching and retrieval evaluation metrics."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.models import EvaluationEvidenceSpan

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _normalize_ws(value: str) -> str:
    return _WS_RE.sub(" ", value).strip().lower()


def _tokenize_words(value: str) -> list[str]:
    return _WORD_RE.findall(value.lower())


@dataclass(slots=True)
class EvaluatedChunkRef:
    """Minimal chunk reference required for deterministic relevance scoring."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    source_page_number: int | None
    source_locator: str | None
    char_start: int | None
    char_end: int | None


def compute_evidence_overlap_ratio(
    chunk: EvaluatedChunkRef,
    span: EvaluationEvidenceSpan,
) -> float:
    """Compute deterministic overlap ratio in [0.0, 1.0] between a chunk and evidence span.

    Rules:
    1. Must match `doc_id`; mismatched documents always yield 0.0.
    2. If `span.page_number` is specified, `chunk.source_page_number` must equal it.
    3. If `span.source_locator` is specified and `span.page_number` is None, locators must match.
    4. When both chunk and span have valid character offsets (`char_start`, `char_end`),
       compute exact char overlap ratio: `overlap_chars / (span.char_end - span.char_start)`.
    5. Otherwise fall back to normalized text match:
       - 1.0 if normalized `span.text` is a substring of normalized `chunk.content`.
       - Else unique word overlap ratio `|span_words ∩ chunk_words| / |span_words|`.
    """
    if chunk.doc_id != span.doc_id:
        return 0.0

    if span.page_number is not None and chunk.source_page_number != span.page_number:
        return 0.0

    if (
        span.page_number is None
        and span.source_locator is not None
        and chunk.source_locator != span.source_locator
    ):
        return 0.0

    if (
        span.char_start is not None
        and span.char_end is not None
        and chunk.char_start is not None
        and chunk.char_end is not None
        and chunk.char_end > chunk.char_start
    ):
        overlap = max(
            0,
            min(chunk.char_end, span.char_end) - max(chunk.char_start, span.char_start),
        )
        span_len = span.char_end - span.char_start
        return overlap / span_len if span_len > 0 else 0.0

    if span.text and span.text.strip():
        norm_span = _normalize_ws(span.text)
        norm_chunk = _normalize_ws(chunk.content)
        if not norm_span or not norm_chunk:
            return 0.0
        if norm_span in norm_chunk:
            return 1.0
        span_words = set(_tokenize_words(norm_span))
        if not span_words:
            return 0.0
        chunk_words = set(_tokenize_words(norm_chunk))
        return len(span_words & chunk_words) / len(span_words)

    return 0.0


def match_evidence_spans(
    chunk: EvaluatedChunkRef,
    evidence_spans: Sequence[EvaluationEvidenceSpan],
    *,
    overlap_threshold: float = 0.5,
) -> list[str]:
    """Return sorted list of evidence_ids matched by `chunk` at or above `overlap_threshold`."""
    matched: list[str] = []
    for span in evidence_spans:
        if compute_evidence_overlap_ratio(chunk, span) >= overlap_threshold:
            matched.append(span.evidence_id)
    return sorted(matched)


def compute_precision_at_k(relevant_retrieved_count: int, k: int) -> float:
    """Compute Precision@K using fixed denominator K (0.0 when K <= 0)."""
    if k <= 0:
        return 0.0
    return relevant_retrieved_count / k


def compute_recall_at_k(unique_matched_evidence_count: int, total_evidence_spans: int) -> float:
    """Compute Recall@K as unique matched evidence spans divided by total annotated spans."""
    if total_evidence_spans <= 0:
        return 0.0
    return unique_matched_evidence_count / total_evidence_spans


def compute_reciprocal_rank(first_relevant_rank: int | None) -> float:
    """Compute reciprocal rank (1 / rank for 1-based rank, else 0.0)."""
    if first_relevant_rank is None or first_relevant_rank < 1:
        return 0.0
    return 1.0 / first_relevant_rank


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100] from non-empty sorted values."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def aggregate_latency_stats(samples_ms: Sequence[float]) -> tuple[float, float, float]:
    """Return (p50_ms, p95_ms, mean_ms) rounded to 4 decimal places."""
    if not samples_ms:
        return 0.0, 0.0, 0.0
    ordered = sorted(float(x) for x in samples_ms)
    p50 = _percentile(ordered, 50.0)
    p95 = _percentile(ordered, 95.0)
    mean = sum(ordered) / len(ordered)
    return round(p50, 4), round(p95, 4), round(mean, 4)
