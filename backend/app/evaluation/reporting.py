"""Generate JSON, CSV, and Markdown reports from chunking evaluation runs."""

import csv
import json
from pathlib import Path

from app.evaluation.models import EvaluationComparisonReport


def _write_summary_json(report: EvaluationComparisonReport, path: Path) -> None:
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


def _write_per_query_csv(report: EvaluationComparisonReport, path: Path) -> None:
    fieldnames = [
        "strategy",
        "question_id",
        "category",
        "top_k",
        "retrieved_count",
        "relevant_retrieved_count",
        "total_evidence_spans",
        "unique_evidence_retrieved",
        "precision_at_k",
        "recall_at_k",
        "reciprocal_rank",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_mean_ms",
        "query",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for strategy_name, result in report.results.items():
            for row in result.per_query_results:
                writer.writerow(
                    {
                        "strategy": strategy_name,
                        "question_id": row.question_id,
                        "category": row.category or "",
                        "top_k": row.top_k,
                        "retrieved_count": row.retrieved_count,
                        "relevant_retrieved_count": row.relevant_retrieved_count,
                        "total_evidence_spans": row.total_evidence_spans,
                        "unique_evidence_retrieved": row.unique_evidence_retrieved,
                        "precision_at_k": row.precision_at_k,
                        "recall_at_k": row.recall_at_k,
                        "reciprocal_rank": row.reciprocal_rank,
                        "latency_p50_ms": row.latency_p50_ms,
                        "latency_p95_ms": row.latency_p95_ms,
                        "latency_mean_ms": row.latency_mean_ms,
                        "query": row.query,
                    }
                )


def _write_chunk_stats_csv(report: EvaluationComparisonReport, path: Path) -> None:
    fieldnames = [
        "strategy",
        "total_chunks",
        "avg_chunk_chars",
        "median_chunk_chars",
        "min_chunk_chars",
        "max_chunk_chars",
        "avg_chunk_tokens",
        "median_chunk_tokens",
        "min_chunk_tokens",
        "max_chunk_tokens",
        "total_source_chars",
        "total_chunk_chars",
        "overlap_pair_count",
        "avg_overlap_chars",
        "overlap_ratio_mean",
        "valid_locator_count",
        "missing_or_invalid_locator_count",
        "valid_locator_pct",
        "ingestion_time_ms",
        "embedding_time_ms",
        "query_embedding_time_ms",
        "chunks_per_document_json",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for strategy_name, result in report.results.items():
            cs = result.chunk_statistics
            writer.writerow(
                {
                    "strategy": strategy_name,
                    "total_chunks": cs.total_chunks,
                    "avg_chunk_chars": cs.avg_chunk_chars,
                    "median_chunk_chars": cs.median_chunk_chars,
                    "min_chunk_chars": cs.min_chunk_chars,
                    "max_chunk_chars": cs.max_chunk_chars,
                    "avg_chunk_tokens": cs.avg_chunk_tokens,
                    "median_chunk_tokens": cs.median_chunk_tokens,
                    "min_chunk_tokens": cs.min_chunk_tokens,
                    "max_chunk_tokens": cs.max_chunk_tokens,
                    "total_source_chars": cs.total_source_chars,
                    "total_chunk_chars": cs.total_chunk_chars,
                    "overlap_pair_count": cs.overlap_pair_count,
                    "avg_overlap_chars": cs.avg_overlap_chars,
                    "overlap_ratio_mean": cs.overlap_ratio_mean,
                    "valid_locator_count": cs.valid_locator_count,
                    "missing_or_invalid_locator_count": cs.missing_or_invalid_locator_count,
                    "valid_locator_pct": cs.valid_locator_pct,
                    "ingestion_time_ms": result.ingestion_time_ms,
                    "embedding_time_ms": result.embedding_time_ms,
                    "query_embedding_time_ms": result.query_embedding_time_ms,
                    "chunks_per_document_json": json.dumps(cs.chunks_per_document, sort_keys=True),
                }
            )


def _render_markdown_report(report: EvaluationComparisonReport) -> str:
    strategies = list(report.results.keys())
    sample_banner = (
        " *(sample dataset for automated testing — not the Phase 11 50-page corpus)*"
        if report.is_sample_dataset
        else ""
    )

    lines: list[str] = [
        "# Chunking Strategy Evaluation Report",
        "",
        "## Objective",
        "",
        "Compare `token` and `recursive_character` chunking strategies offline using identical "
        "documents, annotated ground-truth evidence spans, embedding model, query vectors, "
        "similarity metric, and retrieval settings (no Gemini API calls).",
        "",
        "## Dataset",
        "",
        f"- **Name:** `{report.dataset_name}`{sample_banner}",
        f"- **Version:** `{report.dataset_version}`",
        f"- **Description:** {report.dataset_description or 'N/A'}",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        "",
        "## Environment & Configuration",
        "",
    ]

    for name, res in report.results.items():
        cfg = res.config
        lines.extend(
            [
                f"### Strategy: `{name}`",
                f"- **Chunking params:** `{json.dumps(cfg.chunking_params, sort_keys=True)}`",
                f"- **Embedding model:** `{cfg.embedding_model}` (dim={cfg.embedding_dimension})",
                f"- **Retrieval:** `top_k={cfg.top_k}`, `min_similarity={cfg.min_similarity}`, "
                f"`overlap_threshold={cfg.overlap_threshold}`",
                f"- **Timing:** `warmup_runs={cfg.warmup_runs}`, `repetitions={cfg.repetitions}`",
                f"- **Runtime:** Python `{cfg.python_version}`, `{cfg.platform}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Methodology & Metric Definitions",
            "",
            "- **Relevance:** Chunk-ID-independent matching against stable source-level evidence "
            "spans (exact doc + page/locator match, character overlap ratio when offsets exist, "
            "else normalized text containment / token overlap).",
            f"- **Precision@K:** Relevant retrieved chunks / K. "
            f"{report.precision_denominator_note}",
            "- **Recall@K:** Unique matched evidence spans / total annotated evidence spans.",
            "- **MRR:** Mean of `1 / rank` of the first relevant chunk (`0.0` if none retrieved).",
            "- **Retrieval Latency:** Measured strictly over index search calls after warm-up "
            "runs (excludes chunking, chunk embedding, and query embedding times).",
            "",
            "## Side-by-Side Comparison",
            "",
        ]
    )

    header = "| Metric (unit) | " + " | ".join(f"`{s}`" for s in strategies) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in strategies) + " |"
    lines.extend([header, sep])

    metric_rows = [
        ("Precision@K mean", lambda r: f"{r.precision_at_k_mean:.4f}"),
        ("Recall@K mean", lambda r: f"{r.recall_at_k_mean:.4f}"),
        ("MRR", lambda r: f"{r.mrr:.4f}"),
        ("Retrieval latency p50 (ms)", lambda r: f"{r.latency_p50_ms:.4f}"),
        ("Retrieval latency p95 (ms)", lambda r: f"{r.latency_p95_ms:.4f}"),
        ("Retrieval latency mean (ms)", lambda r: f"{r.latency_mean_ms:.4f}"),
        ("Chunking time (ms)", lambda r: f"{r.ingestion_time_ms:.4f}"),
        ("Chunk embedding time (ms)", lambda r: f"{r.embedding_time_ms:.4f}"),
        ("Query embedding time (ms)", lambda r: f"{r.query_embedding_time_ms:.4f}"),
        ("Total chunks (count)", lambda r: str(r.chunk_statistics.total_chunks)),
        ("Avg chunk length (chars)", lambda r: f"{r.chunk_statistics.avg_chunk_chars:.2f}"),
        ("Median chunk length (chars)", lambda r: f"{r.chunk_statistics.median_chunk_chars:.2f}"),
        ("Min / Max length (chars)", lambda r: (
            f"{r.chunk_statistics.min_chunk_chars} / {r.chunk_statistics.max_chunk_chars}"
        )),
        ("Avg chunk size (tokens)", lambda r: f"{r.chunk_statistics.avg_chunk_tokens:.2f}"),
        ("Median chunk size (tokens)", lambda r: f"{r.chunk_statistics.median_chunk_tokens:.2f}"),
        ("Min / Max size (tokens)", lambda r: (
            f"{r.chunk_statistics.min_chunk_tokens} / {r.chunk_statistics.max_chunk_tokens}"
        )),
        ("Avg adjacent overlap (chars)", lambda r: f"{r.chunk_statistics.avg_overlap_chars:.2f}"),
        ("Valid source locators (%)", lambda r: f"{r.chunk_statistics.valid_locator_pct:.2f}%"),
    ]

    for label, fmt in metric_rows:
        vals = " | ".join(fmt(report.results[s]) for s in strategies)
        lines.append(f"| {label} | {vals} |")

    lines.extend(["", "## Per-Question Results", ""])
    lines.append(
        "| Strategy | Question ID | Retrieved | Relevant | Precision@K | "
        "Recall@K | MRR | p50 (ms) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in strategies:
        for pq in report.results[s].per_query_results:
            lines.append(
                f"| `{s}` | `{pq.question_id}` | {pq.retrieved_count} | "
                f"{pq.relevant_retrieved_count} | {pq.precision_at_k:.4f} | "
                f"{pq.recall_at_k:.4f} | {pq.reciprocal_rank:.4f} | {pq.latency_p50_ms:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This measures **retrieval quality only**, not LLM answer generation or citation "
            "accuracy.",
            "- Results depend on the specific corpus, question set, embedding model, and chunk "
            "parameters used; they do not establish universal superiority of either strategy.",
        ]
    )
    for s in strategies:
        for lim in report.results[s].chunk_statistics.locator_limitations:
            lines.append(f"- `{s}`: {lim}")

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "```bash",
            "python -m app.evaluation.cli run \\",
            "  --dataset <path-to-manifest.json> \\",
            "  --output backend/evaluation_results \\",
            "  --strategy both",
            "```",
            "",
            "## Conclusion",
            "",
        ]
    )
    if len(strategies) == 2:
        a, b = strategies[0], strategies[1]
        ra, rb = report.results[a], report.results[b]
        lines.append(
            f"On `{report.dataset_name}` (v{report.dataset_version}), `{a}` achieved "
            f"Precision@K={ra.precision_at_k_mean:.4f}, Recall@K={ra.recall_at_k_mean:.4f}, "
            f"MRR={ra.mrr:.4f} ({ra.chunk_statistics.total_chunks} chunks), while `{b}` achieved "
            f"Precision@K={rb.precision_at_k_mean:.4f}, Recall@K={rb.recall_at_k_mean:.4f}, "
            f"MRR={rb.mrr:.4f} ({rb.chunk_statistics.total_chunks} chunks). Treat these figures "
            "as dataset-specific observations pending evaluation on the full target corpus."
        )
    else:
        s = strategies[0]
        rs = report.results[s]
        lines.append(
            f"Evaluated `{s}` on `{report.dataset_name}` (v{report.dataset_version}): "
            f"Precision@K={rs.precision_at_k_mean:.4f}, Recall@K={rs.recall_at_k_mean:.4f}, "
            f"MRR={rs.mrr:.4f} ({rs.chunk_statistics.total_chunks} chunks)."
        )
    lines.append("")
    return "\n".join(lines)


def write_evaluation_reports(
    report: EvaluationComparisonReport,
    output_dir: Path,
) -> dict[str, Path]:
    """Write summary JSON, CSV tables, and Markdown comparison report to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_json": output_dir / "summary.json",
        "per_query_csv": output_dir / "per_query_results.csv",
        "chunk_statistics_csv": output_dir / "chunk_statistics.csv",
        "comparison_markdown": output_dir / "comparison_report.md",
    }
    _write_summary_json(report, paths["summary_json"])
    _write_per_query_csv(report, paths["per_query_csv"])
    _write_chunk_stats_csv(report, paths["chunk_statistics_csv"])
    paths["comparison_markdown"].write_text(_render_markdown_report(report), encoding="utf-8")
    return paths
