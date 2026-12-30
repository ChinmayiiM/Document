"""Command-line interface for reproducible offline chunking strategy evaluation."""

import argparse
import hashlib
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from app.core.config import get_settings
from app.evaluation.dataset_loader import EvaluationDatasetError, load_evaluation_dataset
from app.evaluation.reporting import write_evaluation_reports
from app.evaluation.runner import run_evaluation
from app.services.embedding.base import BaseEmbeddingProvider


class _DeterministicHashEmbeddingProvider(BaseEmbeddingProvider):
    """Offline hash-based embedding provider for smoke tests without model downloads."""

    def __init__(self, dimension: int = 384) -> None:
        self.model_name = "offline-deterministic-hash-smoke"
        self.expected_dimension = dimension
        self.batch_size = 32
        self.normalize_embeddings = True

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for item in texts:
            digest = hashlib.sha256(item.encode("utf-8")).digest()
            raw = [
                ((digest[i % len(digest)] / 255.0) - 0.5)
                for i in range(self.expected_dimension)
            ]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vectors.append([x / norm for x in raw])
        return vectors


class _OfflineWordTokenizer:
    """Offline deterministic word-level tokenizer for --offline-smoke runs."""

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {}
        self._i2s: dict[int, str] = {}

    @property
    def name(self) -> str:
        return "offline-word-tokenizer-smoke"

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for tok in text.split():
            tid = self._s2i.get(tok)
            if tid is None:
                tid = len(self._s2i) + 1
                self._s2i[tok] = tid
                self._i2s[tid] = tok
            ids.append(tid)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self._i2s[t] for t in token_ids if t in self._i2s)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse CLI parser for chunking evaluation."""
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation.cli",
        description="Reproducible offline chunking strategy evaluation (no Gemini calls).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run chunking evaluation and emit reports.")
    run_cmd.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the versioned evaluation dataset JSON manifest.",
    )
    run_cmd.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation_results"),
        help="Directory where JSON, CSV, and Markdown reports will be written.",
    )
    run_cmd.add_argument(
        "--strategy",
        choices=["token", "recursive_character", "both"],
        default="both",
        help="Chunking strategy to evaluate.",
    )
    run_cmd.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum retrieved chunks per question (defaults to RETRIEVAL_TOP_K).",
    )
    run_cmd.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Minimum cosine similarity threshold in [0.0, 1.0].",
    )
    run_cmd.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of unmeasured warm-up retrieval passes per strategy.",
    )
    run_cmd.add_argument(
        "--repetitions",
        type=int,
        default=5,
        help="Number of measured retrieval repetitions per question.",
    )
    run_cmd.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.5,
        help="Minimum evidence overlap ratio in (0.0, 1.0] to count a chunk as relevant.",
    )
    run_cmd.add_argument(
        "--token-chunk-size",
        type=int,
        default=None,
        help=(
            "Override token chunk size for this evaluation run only "
            "(defaults to CHUNK_SIZE_TOKENS)."
        ),
    )
    run_cmd.add_argument(
        "--token-chunk-overlap",
        type=int,
        default=None,
        help=(
            "Override token chunk overlap for this evaluation run only "
            "(defaults to CHUNK_OVERLAP_TOKENS)."
        ),
    )
    run_cmd.add_argument(
        "--recursive-chunk-size",
        type=int,
        default=None,
        help=(
            "Override recursive character chunk size for this evaluation run only "
            "(defaults to RECURSIVE_CHUNK_SIZE_CHARS)."
        ),
    )
    run_cmd.add_argument(
        "--recursive-chunk-overlap",
        type=int,
        default=None,
        help=(
            "Override recursive character overlap for this evaluation run only "
            "(defaults to RECURSIVE_CHUNK_OVERLAP_CHARS)."
        ),
    )
    run_cmd.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Use deterministic offline hash embeddings and word tokenizer (smoke testing only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "run":
        parser.error(f"Unsupported command: {args.command}")

    if args.top_k is not None and args.top_k < 1:
        print("Error: --top-k must be >= 1.", file=sys.stderr)
        return 2
    if args.min_similarity is not None and not (0.0 <= args.min_similarity <= 1.0):
        print("Error: --min-similarity must be between 0.0 and 1.0.", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("Error: --warmup must be >= 0.", file=sys.stderr)
        return 2
    if args.repetitions < 1:
        print("Error: --repetitions must be >= 1.", file=sys.stderr)
        return 2
    if not (0.0 < args.overlap_threshold <= 1.0):
        print("Error: --overlap-threshold must be in (0.0, 1.0].", file=sys.stderr)
        return 2

    settings = get_settings()
    overrides: dict[str, int] = {}
    if args.token_chunk_size is not None:
        overrides["chunk_size_tokens"] = args.token_chunk_size
    if args.token_chunk_overlap is not None:
        overrides["chunk_overlap_tokens"] = args.token_chunk_overlap
    if args.recursive_chunk_size is not None:
        overrides["recursive_chunk_size_chars"] = args.recursive_chunk_size
    if args.recursive_chunk_overlap is not None:
        overrides["recursive_chunk_overlap_chars"] = args.recursive_chunk_overlap

    effective_settings = settings.model_copy(update=overrides) if overrides else settings
    if effective_settings.chunk_size_tokens < 1:
        print("Error: --token-chunk-size must be >= 1.", file=sys.stderr)
        return 2
    if not (0 <= effective_settings.chunk_overlap_tokens < effective_settings.chunk_size_tokens):
        print(
            "Error: --token-chunk-overlap must be >= 0 and < token chunk size.",
            file=sys.stderr,
        )
        return 2
    if effective_settings.recursive_chunk_size_chars < 1:
        print("Error: --recursive-chunk-size must be >= 1.", file=sys.stderr)
        return 2
    if not (
        0
        <= effective_settings.recursive_chunk_overlap_chars
        < effective_settings.recursive_chunk_size_chars
    ):
        print(
            "Error: --recursive-chunk-overlap must be >= 0 and < recursive chunk size.",
            file=sys.stderr,
        )
        return 2

    try:
        corpus = load_evaluation_dataset(args.dataset, settings=effective_settings)
    except EvaluationDatasetError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    provider = (
        _DeterministicHashEmbeddingProvider(dimension=effective_settings.embedding_dimension)
        if args.offline_smoke
        else None
    )
    tokenizer = _OfflineWordTokenizer() if args.offline_smoke else None

    report = run_evaluation(
        corpus=corpus,
        settings=effective_settings,
        strategies=args.strategy,
        embedding_provider=provider,
        tokenizer=tokenizer,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
        warmup_runs=args.warmup,
        repetitions=args.repetitions,
        overlap_threshold=args.overlap_threshold,
    )
    written = write_evaluation_reports(report, args.output)
    print(f"Evaluation complete ({len(report.results)} strategy run(s)). Reports written:")
    for label, path in written.items():
        print(f"  - {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
