"""Optional end-to-end smoke test against a live local Ollama instance + PostgreSQL.

Skipped by default in fast/offline runs. Enable with:
    RUN_REAL_OLLAMA_TESTS=1 pytest tests/integration/test_real_ollama_smoke.py -v
"""

import os

import pytest
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.services.generation.answer_service import AnswerGenerationService
from app.services.generation.ollama_provider import OllamaProvider
from app.services.retrieval.retrieval_service import RetrievalService
from tests.integration.test_search_api import (
    ControlledSemanticEmbeddingProvider,
    _seed_indexed_document,
)


@pytest.mark.skipif(
    os.environ.get("RUN_REAL_OLLAMA_TESTS") != "1",
    reason="Set RUN_REAL_OLLAMA_TESTS=1 to run the real local Ollama answer-generation smoke test.",
)
def test_real_ollama_generates_grounded_answer_with_verified_citation(
    pg_session: Session,
) -> None:
    """Calls the configured local Ollama model on PostgreSQL-retrieved chunks."""
    settings = Settings(_env_file=None, retrieval_min_score=0.5)
    embedder = ControlledSemanticEmbeddingProvider()
    doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="refund_policy_smoke.pdf",
        ext=".pdf",
        chunks_spec=[
            (
                2,
                "page:2",
                "Refund Policy",
                "Customers may request a full refund within 30 calendar days of purchase "
                "for annual billing subscriptions.",
            ),
        ],
    )

    provider = OllamaProvider(
        base_url=settings.ollama_base_url,
        model_name=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    try:
        retrieval_service = RetrievalService(settings=settings, embedding_provider=embedder)
        answer_service = AnswerGenerationService(
            settings=settings,
            retrieval_service=retrieval_service,
            llm_provider=provider,
        )

        result = answer_service.generate_answer(
            pg_session,
            question="How many days do customers have to request a full refund for annual billing?",
            top_k=3,
            min_similarity=0.5,
            document_ids=[doc.id],
        )

        assert result.provider is not None
        assert result.provider.llm_called is True
        assert result.status == "answered"
        assert "30" in result.answer
        assert len(result.citations) >= 1
        assert result.citations[0].document_id == doc.id
        assert result.citations[0].source_page_number == 2
        assert result.citations[0].source_locator == "page:2"
    finally:
        provider.close()
