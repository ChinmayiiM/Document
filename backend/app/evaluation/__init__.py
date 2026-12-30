"""Offline, reproducible chunking-strategy evaluation framework."""

from app.evaluation.dataset_loader import (
    EvaluationDatasetError,
    LoadedEvaluationCorpus,
    load_evaluation_dataset,
)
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
    ChunkStatistics,
    EvaluationComparisonReport,
    EvaluationConfig,
    EvaluationDataset,
    EvaluationDocumentSpec,
    EvaluationEvidenceSpan,
    EvaluationQuestion,
    PerQueryEvaluation,
    StrategyEvaluationResult,
)
from app.evaluation.reporting import write_evaluation_reports
from app.evaluation.runner import run_evaluation, run_strategy_evaluation
from app.evaluation.statistics import compute_chunk_statistics

__all__ = [
    "ChunkStatistics",
    "EvaluatedChunkRef",
    "EvaluationComparisonReport",
    "EvaluationConfig",
    "EvaluationDataset",
    "EvaluationDatasetError",
    "EvaluationDocumentSpec",
    "EvaluationEvidenceSpan",
    "EvaluationQuestion",
    "LoadedEvaluationCorpus",
    "PerQueryEvaluation",
    "StrategyEvaluationResult",
    "aggregate_latency_stats",
    "compute_chunk_statistics",
    "compute_evidence_overlap_ratio",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "compute_reciprocal_rank",
    "load_evaluation_dataset",
    "match_evidence_spans",
    "run_evaluation",
    "run_strategy_evaluation",
    "write_evaluation_reports",
]
