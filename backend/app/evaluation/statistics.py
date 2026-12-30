"""Chunk length, overlap, and source-locator coverage statistics."""

import statistics
from collections import Counter
from collections.abc import Sequence

from app.evaluation.models import ChunkStatistics, StrategyChoice
from app.services.chunking.base import GeneratedChunk


def _longest_suffix_prefix_overlap(prev_text: str, next_text: str, max_check: int = 2000) -> int:
    """Return length of longest exact suffix of `prev_text` matching prefix of `next_text`."""
    if not prev_text or not next_text:
        return 0
    limit = min(len(prev_text), len(next_text), max_check)
    for size in range(limit, 0, -1):
        if prev_text.endswith(next_text[:size]):
            return size
    return 0


def _is_valid_locator(chunk: GeneratedChunk) -> bool:
    """Return True when chunk carries a non-empty, non-placeholder source locator."""
    locator = chunk.source_locator
    if not isinstance(locator, str):
        return False
    cleaned = locator.strip()
    if not cleaned or cleaned.lower() in {"none", "null", "unknown"}:
        return False
    if chunk.source_page_number is not None and chunk.source_page_number < 1:
        return False
    return True


def compute_chunk_statistics(
    *,
    strategy_name: StrategyChoice,
    chunks: Sequence[GeneratedChunk],
    total_source_chars: int,
    doc_id_by_uuid: dict[str, str],
) -> ChunkStatistics:
    """Compute explicit character/token size, overlap, and locator coverage statistics."""
    if not chunks:
        return ChunkStatistics(
            strategy_name=strategy_name,
            total_chunks=0,
            avg_chunk_chars=0.0,
            median_chunk_chars=0.0,
            min_chunk_chars=0,
            max_chunk_chars=0,
            avg_chunk_tokens=0.0,
            median_chunk_tokens=0.0,
            min_chunk_tokens=0,
            max_chunk_tokens=0,
            total_source_chars=total_source_chars,
            total_chunk_chars=0,
            chunks_per_document={},
            overlap_pair_count=0,
            avg_overlap_chars=0.0,
            overlap_ratio_mean=0.0,
            valid_locator_count=0,
            missing_or_invalid_locator_count=0,
            valid_locator_pct=0.0,
            locator_limitations=[],
        )

    char_lengths = [len(c.content) for c in chunks]
    token_counts = [c.token_count for c in chunks]

    doc_counts: Counter[str] = Counter()
    for chunk in chunks:
        logical_id = doc_id_by_uuid.get(str(chunk.document_id), str(chunk.document_id))
        doc_counts[logical_id] += 1

    # Measure adjacent chunk overlap strictly within the same source unit (doc + page/locator).
    overlap_chars_list: list[int] = []
    overlap_ratios: list[float] = []
    ordered = sorted(chunks, key=lambda c: (str(c.document_id), c.chunk_index))
    for prev_chunk, curr_chunk in zip(ordered, ordered[1:], strict=False):
        same_unit = (
            prev_chunk.document_id == curr_chunk.document_id
            and prev_chunk.source_locator == curr_chunk.source_locator
            and prev_chunk.source_page_number == curr_chunk.source_page_number
        )
        if not same_unit:
            continue
        overlap_len = _longest_suffix_prefix_overlap(prev_chunk.content, curr_chunk.content)
        overlap_chars_list.append(overlap_len)
        denom = len(prev_chunk.content) or 1
        overlap_ratios.append(overlap_len / denom)

    valid_locators = sum(1 for c in chunks if _is_valid_locator(c))
    missing_locators = len(chunks) - valid_locators
    non_paginated_count = sum(1 for c in chunks if c.source_page_number is None)

    limitations: list[str] = []
    if non_paginated_count > 0:
        limitations.append(
            f"{non_paginated_count} of {len(chunks)} chunks come from non-paginated sources "
            "(DOCX/TXT) with no page number; source_locator is used instead."
        )
    if missing_locators > 0:
        limitations.append(f"{missing_locators} chunks have missing or invalid source_locator.")

    return ChunkStatistics(
        strategy_name=strategy_name,
        total_chunks=len(chunks),
        avg_chunk_chars=round(sum(char_lengths) / len(char_lengths), 2),
        median_chunk_chars=round(float(statistics.median(char_lengths)), 2),
        min_chunk_chars=min(char_lengths),
        max_chunk_chars=max(char_lengths),
        avg_chunk_tokens=round(sum(token_counts) / len(token_counts), 2),
        median_chunk_tokens=round(float(statistics.median(token_counts)), 2),
        min_chunk_tokens=min(token_counts),
        max_chunk_tokens=max(token_counts),
        total_source_chars=total_source_chars,
        total_chunk_chars=sum(char_lengths),
        chunks_per_document=dict(sorted(doc_counts.items())),
        overlap_pair_count=len(overlap_chars_list),
        avg_overlap_chars=(
            round(sum(overlap_chars_list) / len(overlap_chars_list), 2)
            if overlap_chars_list
            else 0.0
        ),
        overlap_ratio_mean=(
            round(sum(overlap_ratios) / len(overlap_ratios), 4)
            if overlap_ratios
            else 0.0
        ),
        valid_locator_count=valid_locators,
        missing_or_invalid_locator_count=missing_locators,
        valid_locator_pct=round((valid_locators / len(chunks)) * 100.0, 2),
        locator_limitations=limitations,
    )
