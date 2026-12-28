"""Optional smoke tests against the live Google Gemini API (standalone and with PostgreSQL).

Skipped by default in fast/offline runs. Enable with:
    RUN_REAL_GEMINI_TESTS=1 pytest tests/integration/test_real_gemini_smoke.py -v -s
"""

import logging
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

import pytest
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMProviderUnavailableError
from app.services.generation.answer_service import AnswerGenerationService
from app.services.generation.base import LLMGenerationRequest
from app.services.generation.citation_validator import CitationValidator
from app.services.generation.context_assembler import ContextAssembler
from app.services.generation.gemini_provider import GeminiProvider
from app.services.generation.prompt_builder import build_grounded_prompts
from app.services.retrieval.retrieval_service import RetrievalService, RetrievedChunk

logger = logging.getLogger(__name__)
_INLINE_MARKER_RE = re.compile(r"\[S\d+\]")

# Bounded timeouts and test-level transient 503 retry parameters.
_SMOKE_REQUEST_TIMEOUT_SECONDS = 30.0
_SMOKE_TEST_OVERALL_TIMEOUT_SECONDS = 90.0
_TRANSIENT_503_MAX_ATTEMPTS = 2
_TRANSIENT_503_RETRY_DELAY_SECONDS = 2.0


def _log_stage(stage: str, test_start: float, detail: str = "") -> None:
    """Emit sanitized progress line with elapsed seconds (never logs secrets or document text)."""
    elapsed = time.perf_counter() - test_start
    suffix = f" ({detail})" if detail else ""
    logger.info("[gemini-smoke +%.2fs] %s%s", elapsed, stage, suffix)
    print(f"[gemini-smoke +{elapsed:.2f}s] {stage}{suffix}", flush=True)


def _is_transient_503_unavailable(exc: BaseException) -> bool:
    """Return True strictly for transient HTTP 503 / UNAVAILABLE Gemini API responses.

    Explicitly returns False for authentication errors, rate-limit/quota errors,
    timeouts, local network errors, 504s, malformed outputs, and citation errors.
    """
    if not isinstance(exc, LLMProviderUnavailableError):
        return False
    cause = exc.__cause__
    if cause is None:
        return False
    code = getattr(cause, "code", None)
    if code is None:
        code = getattr(cause, "status_code", None)
    status = getattr(cause, "status", None)
    normalized_status = str(status).strip().upper() if status else ""
    return code == 503 or (code is None and normalized_status == "UNAVAILABLE")


def _run_with_overall_timeout(fn, *, timeout_seconds: float, stage: str, test_start: float):
    """Execute a blocking stage with an overall wall-clock timeout and sanitized failure message."""
    if timeout_seconds <= 0:
        _log_stage(f"TIMEOUT budget exhausted before {stage}", test_start)
        pytest.fail(
            f"Gemini smoke test overall timeout budget exhausted before stage '{stage}'."
        )
    stage_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn)
        try:
            result = future.result(timeout=timeout_seconds)
        except FuturesTimeoutError as exc:
            stage_elapsed = time.perf_counter() - stage_start
            _log_stage(
                f"TIMEOUT in {stage}",
                test_start,
                f"stage_elapsed={stage_elapsed:.2f}s, limit={timeout_seconds:.1f}s",
            )
            pytest.fail(
                f"Gemini smoke test timed out during stage '{stage}' "
                f"after {stage_elapsed:.2f}s (limit={timeout_seconds:.1f}s)."
            )
            raise exc  # pragma: no cover
    stage_elapsed = time.perf_counter() - stage_start
    _log_stage(f"Completed {stage}", test_start, f"stage_elapsed={stage_elapsed:.2f}s")
    return result


def _run_live_gemini_stage(
    fn,
    *,
    stage: str,
    test_start: float,
    request_timeout_limit: float,
    overall_timeout_seconds: float = _SMOKE_TEST_OVERALL_TIMEOUT_SECONDS,
    max_attempts: int = _TRANSIENT_503_MAX_ATTEMPTS,
    retry_delay_seconds: float = _TRANSIENT_503_RETRY_DELAY_SECONDS,
):
    """Run a live Gemini request with at most one test-level retry on transient 503/UNAVAILABLE."""
    for attempt in range(1, max_attempts + 1):
        remaining_budget = overall_timeout_seconds - (time.perf_counter() - test_start)
        attempt_timeout = min(request_timeout_limit, remaining_budget)
        attempt_stage = (
            stage if attempt == 1 else f"{stage} (retry attempt {attempt}/{max_attempts})"
        )
        try:
            return _run_with_overall_timeout(
                fn,
                timeout_seconds=attempt_timeout,
                stage=attempt_stage,
                test_start=test_start,
            )
        except Exception as exc:
            is_transient_503 = _is_transient_503_unavailable(exc)
            if not is_transient_503 or attempt >= max_attempts:
                raise

            remaining_after_error = overall_timeout_seconds - (time.perf_counter() - test_start)
            if remaining_after_error <= retry_delay_seconds + 1.0:
                _log_stage(
                    f"Skipping retry for {stage} due to insufficient overall timeout budget",
                    test_start,
                    f"attempt={attempt}/{max_attempts}, remaining_s={remaining_after_error:.2f}",
                )
                raise

            _log_stage(
                f"Transient HTTP 503/UNAVAILABLE in {stage}; retrying",
                test_start,
                f"attempt={attempt}/{max_attempts}, delay_s={retry_delay_seconds:.1f}",
            )
            time.sleep(retry_delay_seconds)


def _load_live_gemini_settings() -> Settings:
    """Load Settings with .env support if readable, falling back to process env."""
    get_settings.cache_clear()
    settings = get_settings()
    if not settings.resolved_gemini_api_key:
        pytest.skip("GEMINI_API_KEY is not configured in environment or .env.")
    return settings


@pytest.mark.skipif(
    os.environ.get("RUN_REAL_GEMINI_TESTS") != "1",
    reason="Set RUN_REAL_GEMINI_TESTS=1 to run live Google Gemini API smoke tests.",
)
def test_real_gemini_structured_output_grounded_and_abstention() -> None:
    """Verifies real Gemini API structured JSON output, citation validation, and abstention."""
    test_start = time.perf_counter()
    _log_stage("Test setup start (standalone Gemini connectivity)", test_start)

    settings = _load_live_gemini_settings()
    effective_timeout = min(float(settings.gemini_timeout_seconds), _SMOKE_REQUEST_TIMEOUT_SECONDS)
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        filename="synthetic_policy.txt",
        chunk_index=0,
        text=(
            "Standard hardware warranty coverage lasts 24 months from the delivery date. "
            "Battery packs are covered for 12 months under normal usage."
        ),
        similarity=0.92,
        token_count=24,
        source_page_number=None,
        source_locator="lines:1-2",
        section_title=None,
        char_start=0,
        char_end=135,
        metadata={"source_type": "txt"},
    )
    assembled = ContextAssembler().assemble([chunk])
    validator = CitationValidator()
    _log_stage(
        "Test setup complete",
        test_start,
        f"model={settings.gemini_model}, request_timeout={effective_timeout:.1f}s",
    )

    _log_stage("Gemini client initialization start", test_start)
    provider = GeminiProvider(
        api_key=settings.resolved_gemini_api_key,
        model_name=settings.gemini_model,
        timeout_seconds=effective_timeout,
    )
    _log_stage("Gemini client initialization complete", test_start)

    try:
        # 1. Grounded question answered by the synthetic TXT document
        sys_prompt, usr_prompt = build_grounded_prompts(
            question="How long does standard hardware warranty coverage last?",
            assembled_context=assembled,
        )
        _log_stage("First Gemini request start (grounded)", test_start)
        grounded_resp = _run_live_gemini_stage(
            lambda: provider.generate(
                LLMGenerationRequest(
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                    temperature=settings.gemini_temperature,
                    max_tokens=settings.gemini_max_tokens,
                    expect_json=True,
                )
            ),
            request_timeout_limit=effective_timeout + 10.0,
            stage="first_gemini_request_grounded",
            test_start=test_start,
        )
        _log_stage(
            "Structured response parsing & citation validation start (grounded)",
            test_start,
            f"latency_ms={grounded_resp.latency_ms}, "
            f"prompt_tokens={grounded_resp.prompt_tokens}, "
            f"completion_tokens={grounded_resp.completion_tokens}",
        )
        grounded_validated = validator.validate(
            raw_text=grounded_resp.raw_text,
            assembled_context=assembled,
        )
        assert grounded_validated.sufficient_evidence is True
        assert "24" in grounded_validated.answer
        assert len(grounded_validated.validated_citations) == 1
        cit = grounded_validated.validated_citations[0]
        assert cit.document_id == doc_id
        assert cit.chunk_id == chunk_id
        assert cit.source_page_number is None
        assert cit.source_locator == "lines:1-2"
        _log_stage("Citation validation passed (grounded)", test_start)

        # 2. Unrelated question -> insufficient_evidence with zero citations
        abs_sys, abs_usr = build_grounded_prompts(
            question="What is the company's parental leave duration in Germany?",
            assembled_context=assembled,
        )
        _log_stage("Second Gemini request start (abstention)", test_start)
        abstain_resp = _run_live_gemini_stage(
            lambda: provider.generate(
                LLMGenerationRequest(
                    system_prompt=abs_sys,
                    user_prompt=abs_usr,
                    temperature=settings.gemini_temperature,
                    max_tokens=settings.gemini_max_tokens,
                    expect_json=True,
                )
            ),
            request_timeout_limit=effective_timeout + 10.0,
            stage="second_gemini_request_abstention",
            test_start=test_start,
        )
        _log_stage(
            "Structured response parsing & citation validation start (abstention)",
            test_start,
        )
        abstain_validated = validator.validate(
            raw_text=abstain_resp.raw_text,
            assembled_context=assembled,
        )
        assert abstain_validated.sufficient_evidence is False
        assert abstain_validated.validated_citations == []
        assert _INLINE_MARKER_RE.search(abstain_validated.answer) is None
        _log_stage("Citation validation passed (abstention)", test_start)
    finally:
        provider.close()


@pytest.mark.skipif(
    os.environ.get("RUN_REAL_GEMINI_TESTS") != "1",
    reason="Set RUN_REAL_GEMINI_TESTS=1 to run live Google Gemini API smoke tests.",
)
def test_real_gemini_end_to_end_with_postgresql(pg_session: Session) -> None:
    """Runs full RetrievalService + GeminiProvider + CitationValidator against PostgreSQL."""
    # Lazy import keeps standalone Gemini connectivity test decoupled from PostgreSQL test helpers.
    from tests.integration.test_search_api import (
        ControlledSemanticEmbeddingProvider,
        _seed_indexed_document,
    )

    test_start = time.perf_counter()
    _log_stage("Test setup start (end-to-end PostgreSQL + Gemini)", test_start)

    settings = _load_live_gemini_settings()
    effective_timeout = min(float(settings.gemini_timeout_seconds), _SMOKE_REQUEST_TIMEOUT_SECONDS)
    test_settings = settings.model_copy(
        update={"retrieval_min_score": 0.5, "gemini_timeout_seconds": effective_timeout}
    )
    # Deterministic lightweight embedder — does NOT load Sentence Transformers.
    embedder = ControlledSemanticEmbeddingProvider()
    doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="refund_policy_smoke.txt",
        ext=".txt",
        chunks_spec=[
            (
                None,
                "lines:1-2",
                None,
                "Customers may request a full refund within 30 calendar days of purchase "
                "for annual billing subscriptions.",
            ),
        ],
    )
    _log_stage("Seeded temporary TXT document in PostgreSQL transaction", test_start)

    _log_stage("Gemini client initialization start", test_start)
    provider = GeminiProvider(
        api_key=test_settings.resolved_gemini_api_key,
        model_name=test_settings.gemini_model,
        timeout_seconds=effective_timeout,
    )
    _log_stage("Gemini client initialization complete", test_start)

    try:
        retrieval_service = RetrievalService(settings=test_settings, embedding_provider=embedder)
        answer_service = AnswerGenerationService(
            settings=test_settings,
            retrieval_service=retrieval_service,
            llm_provider=provider,
        )

        # Explicitly measure PostgreSQL retrieval separately from Gemini generation.
        _log_stage("PostgreSQL retrieval check start", test_start)
        retrieval_check = _run_with_overall_timeout(
            lambda: retrieval_service.search(
                pg_session,
                query=(
                    "How many days do customers have to request a full refund "
                    "for annual billing?"
                ),
                top_k=3,
                min_similarity=0.5,
                document_ids=[doc.id],
            ),
            timeout_seconds=min(
                15.0,
                _SMOKE_TEST_OVERALL_TIMEOUT_SECONDS - (time.perf_counter() - test_start),
            ),
            stage="postgresql_retrieval",
            test_start=test_start,
        )
        assert len(retrieval_check.results) == 1

        _log_stage("End-to-end answer generation start (grounded)", test_start)
        grounded = _run_live_gemini_stage(
            lambda: answer_service.generate_answer(
                pg_session,
                question=(
                    "How many days do customers have to request a full refund "
                    "for annual billing?"
                ),
                top_k=3,
                min_similarity=0.5,
                document_ids=[doc.id],
            ),
            request_timeout_limit=effective_timeout + 15.0,
            stage="end_to_end_grounded_answer",
            test_start=test_start,
        )
        assert grounded.provider is not None
        assert grounded.provider.provider == "gemini"
        assert grounded.provider.llm_called is True
        assert grounded.status == "answered"
        assert "30" in grounded.answer
        assert len(grounded.citations) == 1
        assert grounded.citations[0].document_id == doc.id
        assert grounded.citations[0].source_page_number is None
        assert grounded.citations[0].source_locator == "lines:1-2"
        _log_stage("End-to-end grounded answer verified", test_start)

        _log_stage("End-to-end answer generation start (unrelated/no-retrieval)", test_start)
        unrelated = _run_with_overall_timeout(
            lambda: answer_service.generate_answer(
                pg_session,
                question="What is the orbital period of Jupiter's moon Europa?",
                top_k=3,
                min_similarity=0.5,
                document_ids=[doc.id],
            ),
            timeout_seconds=min(
                15.0,
                _SMOKE_TEST_OVERALL_TIMEOUT_SECONDS - (time.perf_counter() - test_start),
            ),
            stage="end_to_end_unrelated_short_circuit",
            test_start=test_start,
        )
        assert unrelated.status == "insufficient_evidence"
        assert unrelated.citations == []
        _log_stage("End-to-end unrelated short-circuit verified", test_start)
    finally:
        provider.close()
