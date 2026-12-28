"""PostgreSQL + pgvector integration tests for Phase 5 grounded answer generation."""

import json
import re
import uuid
from collections.abc import Callable
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.routes.answers import get_answer_service
from app.core.config import Settings
from app.core.exceptions import (
    LLMAuthenticationError,
    LLMGenerationError,
    LLMModelNotFoundError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from app.db.session import get_db
from app.main import create_app
from app.services.generation.answer_service import AnswerGenerationService
from app.services.generation.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
)
from app.services.retrieval.retrieval_service import RetrievalService
from tests.integration.test_search_api import (
    ControlledSemanticEmbeddingProvider,
    _seed_indexed_document,
)

_SOURCE_ATTR_RE = re.compile(
    r'<source id="(?P<sid>[^"]+)" '
    r'document_id="(?P<doc_id>[^"]+)" '
    r'chunk_id="(?P<chunk_id>[^"]+)" '
    r'filename="(?P<filename>[^"]+)" '
    r'chunk_index="(?P<chunk_index>[^"]+)" '
    r'source_page_number="(?P<page>[^"]+)" '
    r'source_locator="(?P<locator>[^"]+)"'
)


class DeterministicFakeLLMProvider(BaseLLMProvider):
    """Deterministic fake LLM provider for PostgreSQL integration tests."""

    provider_name = "fake-gemini"

    def __init__(
        self,
        *,
        responder: Callable[[LLMGenerationRequest], str] | None = None,
        exc: Exception | None = None,
        model_name: str = "gemini-3.5-flash-lite-test",
    ) -> None:
        self.model_name = model_name
        self._responder = responder
        self._exc = exc
        self.calls: list[LLMGenerationRequest] = []

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        self.calls.append(request)
        if self._exc is not None:
            raise self._exc
        if self._responder is not None:
            raw = self._responder(request)
        else:
            matches = list(_SOURCE_ATTR_RE.finditer(request.user_prompt))
            citations = []
            for m in matches:
                page_val = None if m.group("page") == "null" else int(m.group("page"))
                citations.append(
                    {
                        "source_id": m.group("sid"),
                        "document_id": m.group("doc_id"),
                        "chunk_id": m.group("chunk_id"),
                        "source_page_number": page_val,
                        "source_locator": m.group("locator"),
                    }
                )
            refs = ", ".join(f"[{c['source_id']}]" for c in citations)
            raw = json.dumps(
                {
                    "answer": f"Grounded answer supported by retrieved evidence {refs}.",
                    "sufficient_evidence": True,
                    "insufficient_evidence_reason": None,
                    "citations": citations,
                }
            )
        return LLMGenerationResponse(
            raw_text=raw,
            provider_name=self.provider_name,
            model_name=self.model_name,
            prompt_tokens=200,
            completion_tokens=60,
            latency_ms=15.0,
        )


def _build_answers_client(
    pg_session: Session,
    *,
    llm_provider: BaseLLMProvider,
    settings: Settings | None = None,
) -> TestClient:
    effective_settings = settings or Settings(_env_file=None, retrieval_min_score=0.5)
    app = create_app(settings=effective_settings)
    retrieval_service = RetrievalService(
        settings=effective_settings,
        embedding_provider=ControlledSemanticEmbeddingProvider(),
    )
    answer_service = AnswerGenerationService(
        settings=effective_settings,
        retrieval_service=retrieval_service,
        llm_provider=llm_provider,
    )

    def _override_db():
        yield pg_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_answer_service] = lambda: answer_service
    return TestClient(app, raise_server_exceptions=False)


def test_grounded_answer_multi_source_citations_and_metadata_preservation(
    pg_session: Session,
) -> None:
    """Generates grounded answer citing PDF, DOCX, and TXT chunks with exact DB metadata."""
    embedder = ControlledSemanticEmbeddingProvider()
    pdf_doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="security_policy.pdf",
        ext=".pdf",
        chunks_spec=[
            (3, "page:3", "Encryption", "TLS 1.3 encryption is mandatory for all API traffic."),
        ],
    )
    docx_doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="compliance_manual.docx",
        ext=".docx",
        chunks_spec=[
            (
                None,
                "section:1:paragraphs:0-2",
                "Audits",
                "Security compliance audits are conducted annually.",
            ),
        ],
    )
    txt_doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="runbook.txt",
        ext=".txt",
        chunks_spec=[
            (None, "lines:1-8", None, "Security alerts are routed to the on-call engineer."),
        ],
    )

    fake_llm = DeterministicFakeLLMProvider()
    client = _build_answers_client(pg_session, llm_provider=fake_llm)

    resp = client.post(
        "/api/v1/answers",
        json={
            "question": "What are our security encryption and compliance rules?",
            "document_ids": [str(pdf_doc.id), str(docx_doc.id), str(txt_doc.id)],
            "top_k": 5,
            "min_similarity": 0.5,
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert body["rejected_citations"] == []
    assert len(body["citations"]) == 3
    assert body["provider"]["llm_called"] is True
    assert body["retrieval"]["retrieved_chunks_count"] == 3

    by_doc = {c["document_id"]: c for c in body["citations"]}
    assert by_doc[str(pdf_doc.id)]["source_page_number"] == 3
    assert by_doc[str(pdf_doc.id)]["source_locator"] == "page:3"
    assert by_doc[str(docx_doc.id)]["source_page_number"] is None
    assert by_doc[str(docx_doc.id)]["source_locator"] == "section:1:paragraphs:0-2"
    assert by_doc[str(txt_doc.id)]["source_page_number"] is None
    assert by_doc[str(txt_doc.id)]["source_locator"] == "lines:1-8"


def test_document_scoped_answer_excludes_other_documents_and_rejects_unretrieved_citation(
    pg_session: Session,
) -> None:
    """Document-scoped answer only retrieves scoped doc and rejects unretrieved DB chunk IDs."""
    embedder = ControlledSemanticEmbeddingProvider()
    doc_a = _seed_indexed_document(
        pg_session,
        embedder,
        filename="billing_a.pdf",
        ext=".pdf",
        chunks_spec=[(1, "page:1", None, "Full refund within 30 days for annual billing.")],
    )
    doc_b = _seed_indexed_document(
        pg_session,
        embedder,
        filename="billing_b.pdf",
        ext=".pdf",
        chunks_spec=[(2, "page:2", None, "Billing invoices are issued monthly.")],
    )
    # Grab doc_b's real DB chunk ID to verify the validator rejects citing an unretrieved chunk.
    doc_b_chunk_id = str(doc_b.chunks[0].id)

    def _malicious_responder(req: LLMGenerationRequest) -> str:
        first_match = _SOURCE_ATTR_RE.search(req.user_prompt)
        assert first_match is not None
        return json.dumps(
            {
                "answer": "Annual billing allows 30-day refunds [S1].",
                "sufficient_evidence": True,
                "citations": [
                    {
                        "source_id": first_match.group("sid"),
                        "document_id": first_match.group("doc_id"),
                        "chunk_id": first_match.group("chunk_id"),
                        "source_page_number": 1,
                        "source_locator": "page:1",
                        "excerpt": "Full refund within 30 days",
                    },
                    {
                        "source_id": "S2",
                        "document_id": str(doc_b.id),
                        "chunk_id": doc_b_chunk_id,
                        "source_page_number": 2,
                        "source_locator": "page:2",
                    },
                ],
            }
        )

    fake_llm = DeterministicFakeLLMProvider(responder=_malicious_responder)
    client = _build_answers_client(pg_session, llm_provider=fake_llm)

    resp = client.post(
        "/api/v1/answers",
        json={
            "question": "What is the refund billing policy?",
            "document_ids": [str(doc_a.id)],
            "top_k": 5,
            "min_similarity": 0.5,
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert len(body["citations"]) == 1
    assert body["citations"][0]["document_id"] == str(doc_a.id)
    assert len(body["rejected_citations"]) == 1
    assert body["rejected_citations"][0]["raw_chunk_id"] == doc_b_chunk_id
    assert "not present in the retrieved context" in body["rejected_citations"][0]["reason"]


def test_no_relevant_results_returns_insufficient_evidence_without_calling_llm(
    pg_session: Session,
) -> None:
    """When retrieval finds no relevant chunks, the LLM provider is not called."""
    embedder = ControlledSemanticEmbeddingProvider()
    doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="docker_ops.txt",
        ext=".txt",
        chunks_spec=[(None, "lines:1-5", None, "Docker container deployment commands.")],
    )
    fake_llm = DeterministicFakeLLMProvider()
    client = _build_answers_client(pg_session, llm_provider=fake_llm)

    # Query on refund/billing axis is orthogonal to docker axis -> 0 results above 0.5
    resp = client.post(
        "/api/v1/answers",
        json={
            "question": "What is the refund billing policy?",
            "document_ids": [str(doc.id)],
            "min_similarity": 0.5,
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "insufficient_evidence"
    assert body["citations"] == []
    assert body["provider"]["llm_called"] is False
    assert body["retrieval"]["retrieved_chunks_count"] == 0
    assert fake_llm.calls == []


def test_answer_database_and_provider_failures_return_sanitized_errors(
    pg_session: Session,
) -> None:
    """Verifies sanitized HTTP 429/502/503 error handling for DB and LLM provider failures."""
    embedder = ControlledSemanticEmbeddingProvider()
    doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="billing.pdf",
        ext=".pdf",
        chunks_spec=[(1, "page:1", None, "Full refund within 30 days for billing invoices.")],
    )

    # 1. LLM provider unavailable -> 503
    unavail_client = _build_answers_client(
        pg_session,
        llm_provider=DeterministicFakeLLMProvider(exc=LLMProviderUnavailableError()),
    )
    unavail_resp = unavail_client.post(
        "/api/v1/answers",
        json={"question": "refund billing", "document_ids": [str(doc.id)]},
    )
    assert unavail_resp.status_code == 503
    assert unavail_resp.json()["error_code"] == "llm_provider_unavailable"

    # 2. LLM model missing -> 503
    missing_model_client = _build_answers_client(
        pg_session,
        llm_provider=DeterministicFakeLLMProvider(exc=LLMModelNotFoundError()),
    )
    model_resp = missing_model_client.post(
        "/api/v1/answers",
        json={"question": "refund billing", "document_ids": [str(doc.id)]},
    )
    assert model_resp.status_code == 503
    assert model_resp.json()["error_code"] == "llm_model_not_found"

    # 3. LLM authentication error -> 503
    auth_client = _build_answers_client(
        pg_session,
        llm_provider=DeterministicFakeLLMProvider(exc=LLMAuthenticationError()),
    )
    auth_resp = auth_client.post(
        "/api/v1/answers",
        json={"question": "refund billing", "document_ids": [str(doc.id)]},
    )
    assert auth_resp.status_code == 503
    assert auth_resp.json()["error_code"] == "llm_authentication_error"

    # 4. LLM rate limit -> 429
    rate_client = _build_answers_client(
        pg_session,
        llm_provider=DeterministicFakeLLMProvider(exc=LLMRateLimitError()),
    )
    rate_resp = rate_client.post(
        "/api/v1/answers",
        json={"question": "refund billing", "document_ids": [str(doc.id)]},
    )
    assert rate_resp.status_code == 429
    assert rate_resp.json()["error_code"] == "llm_rate_limited"

    # 5. Malformed provider output -> 502
    bad_gen_client = _build_answers_client(
        pg_session,
        llm_provider=DeterministicFakeLLMProvider(exc=LLMGenerationError()),
    )
    gen_resp = bad_gen_client.post(
        "/api/v1/answers",
        json={"question": "refund billing", "document_ids": [str(doc.id)]},
    )
    assert gen_resp.status_code == 502
    assert gen_resp.json()["error_code"] == "llm_generation_error"

    # 6. Database failure during retrieval -> 503 (runs last as rollback clears uncommitted seed)
    db_fail_client = _build_answers_client(pg_session, llm_provider=DeterministicFakeLLMProvider())
    with patch.object(pg_session, "execute", side_effect=SQLAlchemyError("connection reset")):
        db_resp = db_fail_client.post("/api/v1/answers", json={"question": "refund billing"})
    assert db_resp.status_code == 503
    assert db_resp.json()["error_code"] == "database_unavailable"


def test_nonexistent_document_id_in_answers_returns_404(pg_session: Session) -> None:
    """Nonexistent document_ids in POST /api/v1/answers return 404 before calling the LLM."""
    fake_llm = DeterministicFakeLLMProvider()
    client = _build_answers_client(pg_session, llm_provider=fake_llm)
    missing_id = str(uuid.uuid4())

    resp = client.post(
        "/api/v1/answers",
        json={"question": "refund billing", "document_ids": [missing_id]},
    )
    assert resp.status_code == 404
    assert resp.json()["error_code"] == "not_found"
    assert missing_id in resp.json()["details"]["missing_document_ids"]
    assert fake_llm.calls == []
