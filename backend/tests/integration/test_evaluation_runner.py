"""Integration tests for isolated offline chunking strategy evaluation."""

import json
from pathlib import Path
from unittest.mock import patch

from app.core.config import Settings
from app.evaluation.cli import main as eval_cli_main
from app.evaluation.dataset_loader import load_evaluation_dataset
from app.evaluation.reporting import write_evaluation_reports
from app.evaluation.runner import run_evaluation
from tests.integration.test_indexing_pipeline import DeterministicMockEmbeddingProvider
from tests.unit.test_chunking_service import DeterministicWordTokenizer


def test_both_strategies_evaluate_independently_on_same_questions(tmp_path: Path) -> None:
    """Both strategies run with identical questions, zero Gemini calls, and isolated indexes."""
    corpus = load_evaluation_dataset(Path("evaluation_datasets/sample_v1.json"))
    settings = Settings(
        _env_file=None,
        chunk_size_tokens=15,
        chunk_overlap_tokens=3,
        recursive_chunk_size_chars=95,
        recursive_chunk_overlap_chars=15,
    )
    provider = DeterministicMockEmbeddingProvider(expected_dimension=384)
    tokenizer = DeterministicWordTokenizer()

    # Ensure GeminiProvider is never instantiated during evaluation.
    with patch("app.services.generation.gemini_provider.GeminiProvider.__init__") as mock_gemini:
        report = run_evaluation(
            corpus=corpus,
            settings=settings,
            strategies="both",
            embedding_provider=provider,
            tokenizer=tokenizer,
            top_k=3,
            min_similarity=0.0,
            warmup_runs=1,
            repetitions=3,
        )
        mock_gemini.assert_not_called()

    assert set(report.results.keys()) == {"token", "recursive_character"}
    tok_res = report.results["token"]
    rec_res = report.results["recursive_character"]

    # Identical question set evaluated for both strategies
    tok_qids = [q.question_id for q in tok_res.per_query_results]
    rec_qids = [q.question_id for q in rec_res.per_query_results]
    assert tok_qids == rec_qids == [q.question_id for q in corpus.dataset.questions]

    # Strict isolation: chunk IDs from one strategy never appear in the other
    tok_cids = {c.chunk_id for q in tok_res.per_query_results for c in q.candidates}
    rec_cids = {c.chunk_id for q in rec_res.per_query_results for c in q.candidates}
    assert tok_cids.isdisjoint(rec_cids)

    # Reports serialize cleanly with all expected metrics
    paths = write_evaluation_reports(report, tmp_path)
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    for strat in ("token", "recursive_character"):
        assert "precision_at_k_mean" in summary["results"][strat]
        assert "recall_at_k_mean" in summary["results"][strat]
        assert "mrr" in summary["results"][strat]
        assert "chunk_statistics" in summary["results"][strat]
        assert summary["results"][strat]["chunk_statistics"]["valid_locator_pct"] == 100.0


def test_evaluation_cli_offline_smoke_end_to_end(tmp_path: Path) -> None:
    """CLI executes both strategies offline and writes all four required report artifacts."""
    out_dir = tmp_path / "results"
    rc = eval_cli_main(
        [
            "run",
            "--dataset",
            "evaluation_datasets/sample_v1.json",
            "--output",
            str(out_dir),
            "--strategy",
            "both",
            "--top-k",
            "3",
            "--min-similarity",
            "0.0",
            "--warmup",
            "1",
            "--repetitions",
            "2",
            "--offline-smoke",
        ]
    )
    assert rc == 0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "per_query_results.csv").is_file()
    assert (out_dir / "chunk_statistics.csv").is_file()
    assert (out_dir / "comparison_report.md").is_file()


def test_evaluation_cli_chunk_overrides_and_output_isolation(tmp_path: Path) -> None:
    """Controlled run overrides record exact params and keep baseline output untouched."""
    exp1_dir = tmp_path / "corpus_v1"
    exp2_dir = tmp_path / "corpus_v1_controlled"

    rc1 = eval_cli_main(
        [
            "run",
            "--dataset",
            "evaluation_datasets/sample_v1.json",
            "--output",
            str(exp1_dir),
            "--strategy",
            "both",
            "--top-k",
            "3",
            "--min-similarity",
            "0.0",
            "--warmup",
            "0",
            "--repetitions",
            "1",
            "--offline-smoke",
        ]
    )
    assert rc1 == 0
    exp1_before = {
        name: (exp1_dir / name).read_bytes()
        for name in (
            "summary.json",
            "per_query_results.csv",
            "chunk_statistics.csv",
            "comparison_report.md",
        )
    }

    rc2 = eval_cli_main(
        [
            "run",
            "--dataset",
            "evaluation_datasets/sample_v1.json",
            "--output",
            str(exp2_dir),
            "--strategy",
            "both",
            "--top-k",
            "3",
            "--min-similarity",
            "0.0",
            "--warmup",
            "0",
            "--repetitions",
            "1",
            "--token-chunk-size",
            "160",
            "--token-chunk-overlap",
            "24",
            "--recursive-chunk-size",
            "1000",
            "--recursive-chunk-overlap",
            "150",
            "--offline-smoke",
        ]
    )
    assert rc2 == 0

    # Experiment 1 files must be completely untouched.
    for name, before_bytes in exp1_before.items():
        assert (exp1_dir / name).read_bytes() == before_bytes

    # Experiment 2 records the exact controlled parameters.
    summary = json.loads((exp2_dir / "summary.json").read_text(encoding="utf-8"))
    tok_params = summary["results"]["token"]["config"]["chunking_params"]
    rec_params = summary["results"]["recursive_character"]["config"]["chunking_params"]
    assert tok_params["chunk_size_tokens"] == 160
    assert tok_params["chunk_overlap_tokens"] == 24
    assert rec_params["chunk_size_chars"] == 1000
    assert rec_params["chunk_overlap_chars"] == 150


def test_evaluation_cli_rejects_invalid_chunk_overrides(tmp_path: Path) -> None:
    """Invalid chunk sizes or overlaps fail cleanly with exit code 2."""
    rc = eval_cli_main(
        [
            "run",
            "--dataset",
            "evaluation_datasets/sample_v1.json",
            "--output",
            str(tmp_path / "invalid"),
            "--token-chunk-size",
            "160",
            "--token-chunk-overlap",
            "160",
            "--offline-smoke",
        ]
    )
    assert rc == 2

    rc2 = eval_cli_main(
        [
            "run",
            "--dataset",
            "evaluation_datasets/sample_v1.json",
            "--output",
            str(tmp_path / "invalid2"),
            "--recursive-chunk-size",
            "100",
            "--recursive-chunk-overlap",
            "-1",
            "--offline-smoke",
        ]
    )
    assert rc2 == 2
