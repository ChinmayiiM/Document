"""Orchestrate reproducible, isolated evaluation of chunking strategies."""

import platform
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime

from app.core.config import Settings
from app.evaluation.dataset_loader import LoadedEvaluationCorpus
from app.evaluation.metrics import (
    aggregate_latency_stats,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    match_evidence_spans,
)
from app.evaluation.models import (
    EvaluationComparisonReport,
    EvaluationConfig,
    PerQueryEvaluation,
    RetrievedCandidate,
    StrategyChoice,
    StrategyEvaluationResult,
)
from app.evaluation.retrieval import InMemoryVectorIndex
from app.evaluation.statistics import compute_chunk_statistics
from app.services.chunking.factory import get_chunking_strategy
from app.services.chunking.tokenizer import TokenizerProtocol
from app.services.embedding.base import BaseEmbeddingProvider
from app.services.embedding.embedding_factory import get_embedding_provider
from app.services.retrieval.query_embedding_service import QueryEmbeddingService


def _resolve_strategies(selection: Sequence[StrategyChoice] | str) -> list[StrategyChoice]:
    if isinstance(selection, str):
        if selection == "both":
            return ["token", "recursive_character"]
        if selection in ("token", "recursive_character"):
            return [selection]  # type: ignore[list-item]
        raise ValueError(f"Unsupported strategy selection: '{selection}'.")
    resolved: list[StrategyChoice] = []
    for item in selection:
        if item not in ("token", "recursive_character"):
            raise ValueError(f"Unsupported strategy: '{item}'.")
        if item not in resolved:
            resolved.append(item)
    if not resolved:
        raise ValueError("At least one chunking strategy must be selected.")
    return resolved


def run_strategy_evaluation(
    *,
    corpus: LoadedEvaluationCorpus,
    settings: Settings,
    strategy_name: StrategyChoice,
    embedding_provider: BaseEmbeddingProvider,
    query_vectors_by_qid: dict[str, list[float]],
    query_embedding_time_ms: float,
    top_k: int,
    min_similarity: float,
    warmup_runs: int,
    repetitions: int,
    overlap_threshold: float = 0.5,
    tokenizer: TokenizerProtocol | None = None,
) -> StrategyEvaluationResult:
    """Evaluate a single chunking strategy in complete isolation without Gemini calls."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if not (0.0 <= min_similarity <= 1.0):
        raise ValueError("min_similarity must be between 0.0 and 1.0.")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0.")
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1.")
    if not (0.0 < overlap_threshold <= 1.0):
        raise ValueError("overlap_threshold must be in (0.0, 1.0].")

    strategy = get_chunking_strategy(settings, strategy=strategy_name, tokenizer=tokenizer)

    # 1. Ingestion / chunking phase (measured separately from retrieval-only latency).
    t_chunk_start = time.perf_counter()
    generated_chunks = strategy.chunk_source_units(corpus.units)
    ingestion_time_ms = round((time.perf_counter() - t_chunk_start) * 1000.0, 4)

    chunk_stats = compute_chunk_statistics(
        strategy_name=strategy_name,
        chunks=generated_chunks,
        total_source_chars=corpus.total_source_chars,
        doc_id_by_uuid=corpus.logical_id_by_doc_uuid,
    )

    # 2. Chunk embedding phase (measured separately from retrieval-only latency).
    t_embed_start = time.perf_counter()
    vectors = (
        embedding_provider.embed_texts([c.content for c in generated_chunks])
        if generated_chunks
        else []
    )
    embedding_time_ms = round((time.perf_counter() - t_embed_start) * 1000.0, 4)

    # 3. Build isolated strategy-specific index.
    index = InMemoryVectorIndex(
        chunks=generated_chunks,
        vectors=vectors,
        logical_id_by_doc_uuid=corpus.logical_id_by_doc_uuid,
    )

    # 4. Warm-up runs (discarded from latency statistics).
    for _ in range(warmup_runs):
        for q in corpus.dataset.questions:
            index.search(
                query_vector=query_vectors_by_qid[q.question_id],
                top_k=top_k,
                min_similarity=min_similarity,
            )

    # 5. Measured retrieval-only evaluations.
    per_query_results: list[PerQueryEvaluation] = []
    all_latency_samples: list[float] = []

    for q in corpus.dataset.questions:
        qvec = query_vectors_by_qid[q.question_id]
        run_latencies: list[float] = []
        last_hits = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            last_hits = index.search(
                query_vector=qvec,
                top_k=top_k,
                min_similarity=min_similarity,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            run_latencies.append(round(elapsed_ms, 4))
            all_latency_samples.append(elapsed_ms)

        candidates: list[RetrievedCandidate] = []
        unique_matched_evidence: set[str] = set()
        relevant_retrieved_count = 0
        first_relevant_rank: int | None = None

        for rank, hit in enumerate(last_hits, start=1):
            matched_ids = match_evidence_spans(
                hit.chunk,
                q.evidence_spans,
                overlap_threshold=overlap_threshold,
            )
            is_rel = bool(matched_ids)
            if is_rel:
                relevant_retrieved_count += 1
                unique_matched_evidence.update(matched_ids)
                if first_relevant_rank is None:
                    first_relevant_rank = rank
            candidates.append(
                RetrievedCandidate(
                    rank=rank,
                    chunk_id=hit.chunk.chunk_id,
                    doc_id=hit.chunk.doc_id,
                    chunk_index=hit.chunk.chunk_index,
                    similarity=round(hit.similarity, 6),
                    source_page_number=hit.chunk.source_page_number,
                    source_locator=hit.chunk.source_locator,
                    section_title=None,
                    char_start=hit.chunk.char_start,
                    char_end=hit.chunk.char_end,
                    matched_evidence_ids=matched_ids,
                    is_relevant=is_rel,
                )
            )

        p_at_k = compute_precision_at_k(relevant_retrieved_count, top_k)
        r_at_k = compute_recall_at_k(len(unique_matched_evidence), len(q.evidence_spans))
        rr = compute_reciprocal_rank(first_relevant_rank)
        qp50, qp95, qmean = aggregate_latency_stats(run_latencies)

        per_query_results.append(
            PerQueryEvaluation(
                question_id=q.question_id,
                query=q.query,
                category=q.category,
                top_k=top_k,
                retrieved_count=len(candidates),
                relevant_retrieved_count=relevant_retrieved_count,
                total_evidence_spans=len(q.evidence_spans),
                unique_evidence_retrieved=len(unique_matched_evidence),
                precision_at_k=round(p_at_k, 6),
                recall_at_k=round(r_at_k, 6),
                reciprocal_rank=round(rr, 6),
                latency_ms_runs=run_latencies,
                latency_p50_ms=qp50,
                latency_p95_ms=qp95,
                latency_mean_ms=qmean,
                candidates=candidates,
            )
        )

    n_q = len(per_query_results) or 1
    p_mean = round(sum(r.precision_at_k for r in per_query_results) / n_q, 6)
    r_mean = round(sum(r.recall_at_k for r in per_query_results) / n_q, 6)
    mrr = round(sum(r.reciprocal_rank for r in per_query_results) / n_q, 6)
    lat_p50, lat_p95, lat_mean = aggregate_latency_stats(all_latency_samples)

    config = EvaluationConfig(
        dataset_name=corpus.dataset.dataset_name,
        dataset_version=corpus.dataset.dataset_version,
        is_sample_dataset=corpus.dataset.is_sample_dataset,
        strategy_name=strategy_name,
        chunking_params=dict(strategy.strategy_config),
        embedding_model=embedding_provider.model_name,
        embedding_dimension=embedding_provider.expected_dimension,
        top_k=top_k,
        min_similarity=min_similarity,
        warmup_runs=warmup_runs,
        repetitions=repetitions,
        overlap_threshold=overlap_threshold,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        timestamp_utc=datetime.now(UTC).isoformat(),
    )

    return StrategyEvaluationResult(
        config=config,
        chunk_statistics=chunk_stats,
        ingestion_time_ms=ingestion_time_ms,
        embedding_time_ms=embedding_time_ms,
        query_embedding_time_ms=query_embedding_time_ms,
        precision_at_k_mean=p_mean,
        recall_at_k_mean=r_mean,
        mrr=mrr,
        latency_p50_ms=lat_p50,
        latency_p95_ms=lat_p95,
        latency_mean_ms=lat_mean,
        per_query_results=per_query_results,
    )


def run_evaluation(
    *,
    corpus: LoadedEvaluationCorpus,
    settings: Settings,
    strategies: Sequence[StrategyChoice] | str = "both",
    embedding_provider: BaseEmbeddingProvider | None = None,
    tokenizer: TokenizerProtocol | None = None,
    top_k: int | None = None,
    min_similarity: float | None = None,
    warmup_runs: int = 2,
    repetitions: int = 5,
    overlap_threshold: float = 0.5,
) -> EvaluationComparisonReport:
    """Run identical offline retrieval evaluations across the requested strategies."""
    selected = _resolve_strategies(strategies)
    provider = embedding_provider or get_embedding_provider(settings)
    effective_top_k = settings.retrieval_top_k if top_k is None else top_k
    effective_min_sim = settings.retrieval_min_score if min_similarity is None else min_similarity

    # Embed all queries ONCE using production QueryEmbeddingService so every strategy
    # receives identical query vectors.
    q_embedder = QueryEmbeddingService(settings=settings, embedding_provider=provider)
    t_q_start = time.perf_counter()
    query_vectors_by_qid: dict[str, list[float]] = {}
    for q in corpus.dataset.questions:
        _, qvec = q_embedder.embed_query(q.query)
        query_vectors_by_qid[q.question_id] = qvec
    query_embedding_time_ms = round((time.perf_counter() - t_q_start) * 1000.0, 4)

    results: dict[str, StrategyEvaluationResult] = {}
    for strategy_name in selected:
        results[strategy_name] = run_strategy_evaluation(
            corpus=corpus,
            settings=settings,
            strategy_name=strategy_name,
            embedding_provider=provider,
            query_vectors_by_qid=query_vectors_by_qid,
            query_embedding_time_ms=query_embedding_time_ms,
            top_k=effective_top_k,
            min_similarity=effective_min_sim,
            warmup_runs=warmup_runs,
            repetitions=repetitions,
            overlap_threshold=overlap_threshold,
            tokenizer=tokenizer,
        )

    return EvaluationComparisonReport(
        dataset_name=corpus.dataset.dataset_name,
        dataset_version=corpus.dataset.dataset_version,
        dataset_description=corpus.dataset.description,
        is_sample_dataset=corpus.dataset.is_sample_dataset,
        generated_at_utc=datetime.now(UTC).isoformat(),
        results=results,
    )
