"""PostgreSQL + pgvector integration tests for Phase 7 persistent conversations."""

import json
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.routes.conversations import get_conversation_service
from app.core.config import Settings
from app.core.exceptions import (
    LLMAuthenticationError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from app.db.session import get_db
from app.main import create_app
from app.models.conversation import Conversation, ConversationDocument, Message, MessageCitation
from app.models.document import ChunkEmbedding, Document, DocumentChunk, DocumentStatus
from app.services.conversation_service import ConversationService
from app.services.generation.answer_service import AnswerGenerationService
from app.services.generation.base import BaseLLMProvider, LLMGenerationRequest
from app.services.retrieval.retrieval_service import RetrievalService
from tests.integration.test_answers_api import _SOURCE_ATTR_RE, DeterministicFakeLLMProvider
from tests.integration.test_search_api import (
    ControlledSemanticEmbeddingProvider,
    _seed_indexed_document,
)


def _build_conversation_client(
    pg_session: Session,
    *,
    llm_provider: BaseLLMProvider,
    settings: Settings | None = None,
) -> TestClient:
    effective_settings = settings or Settings(
        _env_file=None,
        retrieval_min_score=0.5,
        conversation_history_max_messages=6,
        conversation_history_max_chars=4000,
    )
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
    conv_service = ConversationService(
        settings=effective_settings,
        answer_service=answer_service,
    )

    def _override_db():
        yield pg_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_conversation_service] = lambda: conv_service
    return TestClient(app, raise_server_exceptions=False)


def _seed_incomplete_document(pg_session: Session, filename: str = "pending.pdf") -> Document:
    doc = Document(
        original_filename=filename,
        stored_filename=f"{uuid.uuid4()}_{filename}",
        storage_path=f"/tmp/test/{uuid.uuid4()}_{filename}",
        mime_type="application/pdf",
        file_extension=".pdf",
        file_size_bytes=512,
        checksum_sha256=uuid.uuid4().hex + uuid.uuid4().hex,
        status=DocumentStatus.PROCESSING.value,
        page_count=1,
        chunk_count=0,
    )
    pg_session.add(doc)
    pg_session.commit()
    pg_session.refresh(doc)
    return doc


def test_conversation_crud_and_pagination(pg_session: Session) -> None:
    client = _build_conversation_client(pg_session, llm_provider=DeterministicFakeLLMProvider())

    c1 = client.post("/api/v1/conversations", json={"title": "First Chat"})
    assert c1.status_code == 201
    c1_id = c1.json()["id"]
    assert c1.json()["title"] == "First Chat"
    assert c1.json()["scope_all_documents"] is False
    assert c1.json()["document_count"] == 0
    assert c1.json()["message_count"] == 0

    c2 = client.post("/api/v1/conversations", json={"title": "Second Chat"})
    assert c2.status_code == 201

    listed = client.get("/api/v1/conversations?page=1&page_size=1")
    assert listed.status_code == 200
    body = listed.json()
    assert body["total"] >= 2
    assert len(body["items"]) == 1
    assert body["total_pages"] >= 2

    detail = client.get(f"/api/v1/conversations/{c1_id}")
    assert detail.status_code == 200
    assert detail.json()["title"] == "First Chat"

    renamed = client.patch(f"/api/v1/conversations/{c1_id}", json={"title": "Renamed Chat"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed Chat"

    missing = client.get(f"/api/v1/conversations/{uuid.uuid4()}")
    assert missing.status_code == 404

    invalid_id = client.get("/api/v1/conversations/not-a-uuid")
    assert invalid_id.status_code == 422

    deleted = client.delete(f"/api/v1/conversations/{c1_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get(f"/api/v1/conversations/{c1_id}").status_code == 404


def test_document_association_validation_and_empty_conversation(pg_session: Session) -> None:
    embedder = ControlledSemanticEmbeddingProvider()
    fake_llm = DeterministicFakeLLMProvider()
    client = _build_conversation_client(pg_session, llm_provider=fake_llm)

    completed_doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="billing.pdf",
        ext=".pdf",
        chunks_spec=[(1, "page:1", "Billing", "Billing refund policy details")],
    )
    incomplete_doc = _seed_incomplete_document(pg_session)

    conv_id = client.post("/api/v1/conversations", json={"title": "Scoped"}).json()["id"]

    # Empty conversation must NOT search all documents or call Gemini.
    empty_msg = client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        json={"question": "alpha billing policy?"},
    )
    assert empty_msg.status_code == 201
    empty_body = empty_msg.json()
    assert empty_body["assistant_message"]["status"] == "insufficient_evidence"
    assert empty_body["insufficient_evidence_reason"] == "no_attached_documents"
    assert empty_body["provider"]["llm_called"] is False
    assert len(fake_llm.calls) == 0

    # Reject missing document.
    missing_attach = client.post(
        f"/api/v1/conversations/{conv_id}/documents",
        json={"document_ids": [str(uuid.uuid4())]},
    )
    assert missing_attach.status_code == 404

    # Reject incomplete document.
    incomplete_attach = client.post(
        f"/api/v1/conversations/{conv_id}/documents",
        json={"document_ids": [str(incomplete_doc.id)]},
    )
    assert incomplete_attach.status_code == 422

    # Attach completed document.
    attached = client.post(
        f"/api/v1/conversations/{conv_id}/documents",
        json={"document_ids": [str(completed_doc.id)]},
    )
    assert attached.status_code == 200
    assert attached.json()["total"] == 1
    assert attached.json()["documents"][0]["id"] == str(completed_doc.id)

    # Prevent duplicate association.
    dup = client.post(
        f"/api/v1/conversations/{conv_id}/documents",
        json={"document_ids": [str(completed_doc.id)]},
    )
    assert dup.status_code == 409

    # Detach preserves underlying document.
    detach = client.delete(f"/api/v1/conversations/{conv_id}/documents/{completed_doc.id}")
    assert detach.status_code == 200
    assert pg_session.get(Document, completed_doc.id) is not None
    assert (
        client.get(f"/api/v1/conversations/{conv_id}/documents").json()["total"] == 0
    )


def test_multiturn_grounding_citations_isolation_and_delete_preserves_docs(
    pg_session: Session,
) -> None:
    embedder = ControlledSemanticEmbeddingProvider()
    fake_llm = DeterministicFakeLLMProvider()
    client = _build_conversation_client(pg_session, llm_provider=fake_llm)

    doc_alpha = _seed_indexed_document(
        pg_session,
        embedder,
        filename="alpha.pdf",
        ext=".pdf",
        chunks_spec=[(3, "page:3", "Alpha Section", "billing refund policy details")],
    )
    doc_beta = _seed_indexed_document(
        pg_session,
        embedder,
        filename="beta.docx",
        ext=".docx",
        chunks_spec=[
            (None, "section:1:paragraphs:0-2", "Beta Section", "security encryption compliance")
        ],
    )

    conv_a = client.post(
        "/api/v1/conversations",
        json={"title": "Alpha Thread", "document_ids": [str(doc_alpha.id)]},
    ).json()["id"]
    conv_b = client.post(
        "/api/v1/conversations",
        json={"title": "Beta Thread", "document_ids": [str(doc_beta.id)]},
    ).json()["id"]

    # Turn 1 in conv_a retrieves ONLY alpha.pdf.
    turn1 = client.post(
        f"/api/v1/conversations/{conv_a}/messages",
        json={"question": "billing policy"},
    )
    assert turn1.status_code == 201
    t1_body = turn1.json()
    assert t1_body["user_message"]["sequence_number"] == 1
    assert t1_body["assistant_message"]["sequence_number"] == 2
    assert t1_body["assistant_message"]["status"] == "completed"
    t1_cits = t1_body["assistant_message"]["citations"]
    assert len(t1_cits) == 1
    assert t1_cits[0]["document_id"] == str(doc_alpha.id)
    assert t1_cits[0]["source_page_number"] == 3
    assert t1_cits[0]["source_locator"] == "page:3"
    assert t1_cits[0]["is_verified"] is True

    # Turn 2 in conv_a includes bounded prior history labeled NOT AUTHORITATIVE EVIDENCE.
    turn2 = client.post(
        f"/api/v1/conversations/{conv_a}/messages",
        json={"question": "billing refund follow-up"},
    )
    assert turn2.status_code == 201
    assert turn2.json()["user_message"]["sequence_number"] == 3
    assert turn2.json()["assistant_message"]["sequence_number"] == 4
    second_prompt = fake_llm.calls[-1].user_prompt
    assert "PRIOR CONVERSATION HISTORY" in second_prompt
    assert "NOT AUTHORITATIVE EVIDENCE" in second_prompt
    assert "billing policy" in second_prompt

    # Empty retrieval in conv_a (asking about beta's topic) skips calling Gemini.
    calls_before = len(fake_llm.calls)
    cross_doc = client.post(
        f"/api/v1/conversations/{conv_a}/messages",
        json={"question": "security encryption compliance"},
    )
    assert cross_doc.status_code == 201
    assert cross_doc.json()["assistant_message"]["status"] == "insufficient_evidence"
    assert cross_doc.json()["provider"]["llm_called"] is False
    assert len(fake_llm.calls) == calls_before

    # conv_b retrieves DOCX locator with source_page_number=None and has zero leakage from conv_a.
    turn_b = client.post(
        f"/api/v1/conversations/{conv_b}/messages",
        json={"question": "security encryption"},
    )
    assert turn_b.status_code == 201
    b_cits = turn_b.json()["assistant_message"]["citations"]
    assert len(b_cits) == 1
    assert b_cits[0]["document_id"] == str(doc_beta.id)
    assert b_cits[0]["source_page_number"] is None
    assert b_cits[0]["source_locator"] == "section:1:paragraphs:0-2"
    assert "billing policy" not in fake_llm.calls[-1].user_prompt

    # Verify chronological listing & isolation.
    hist_a = client.get(f"/api/v1/conversations/{conv_a}/messages")
    assert hist_a.status_code == 200
    assert [m["sequence_number"] for m in hist_a.json()["items"]] == [1, 2, 3, 4, 5, 6]

    hist_b = client.get(f"/api/v1/conversations/{conv_b}/messages")
    assert hist_b.status_code == 200
    assert [m["sequence_number"] for m in hist_b.json()["items"]] == [1, 2]

    # Deleting conv_a cascades messages/citations/links while preserving documents & embeddings.
    del_res = client.delete(f"/api/v1/conversations/{conv_a}")
    assert del_res.status_code == 200
    assert pg_session.get(Conversation, uuid.UUID(conv_a)) is None
    assert (
        pg_session.execute(
            select(func.count(Message.id)).where(Message.conversation_id == uuid.UUID(conv_a))
        ).scalar_one()
        == 0
    )
    assert (
        pg_session.execute(
            select(func.count(ConversationDocument.document_id)).where(
                ConversationDocument.conversation_id == uuid.UUID(conv_a)
            )
        ).scalar_one()
        == 0
    )
    assert pg_session.get(Document, doc_alpha.id) is not None
    assert (
        pg_session.execute(
            select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc_alpha.id)
        ).scalar_one()
        == 1
    )
    assert (
        pg_session.execute(
            select(func.count(ChunkEmbedding.id))
            .join(DocumentChunk, ChunkEmbedding.chunk_id == DocumentChunk.id)
            .where(DocumentChunk.document_id == doc_alpha.id)
        ).scalar_one()
        == 1
    )


def test_invalid_citations_are_not_persisted(pg_session: Session) -> None:
    def _hallucinating_responder(request: LLMGenerationRequest) -> str:
        match = _SOURCE_ATTR_RE.search(request.user_prompt)
        assert match is not None
        return json.dumps(
            {
                "answer": "Valid [S1] and fabricated [S99].",
                "sufficient_evidence": True,
                "insufficient_evidence_reason": None,
                "citations": [
                    {
                        "source_id": match.group("sid"),
                        "document_id": match.group("doc_id"),
                        "chunk_id": match.group("chunk_id"),
                        "source_page_number": int(match.group("page")),
                        "source_locator": match.group("locator"),
                    },
                    {
                        "source_id": "S99",
                        "document_id": str(uuid.uuid4()),
                        "chunk_id": str(uuid.uuid4()),
                        "source_page_number": 999,
                        "source_locator": "page:999",
                    },
                ],
            }
        )

    embedder = ControlledSemanticEmbeddingProvider()
    client = _build_conversation_client(
        pg_session,
        llm_provider=DeterministicFakeLLMProvider(responder=_hallucinating_responder),
    )
    doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="verify.pdf",
        ext=".pdf",
        chunks_spec=[(1, "page:1", "Section 1", "billing verified content")],
    )
    conv_id = client.post(
        "/api/v1/conversations",
        json={"title": "Citation Check", "document_ids": [str(doc.id)]},
    ).json()["id"]

    res = client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        json={"question": "billing verified"},
    )
    assert res.status_code == 201
    body = res.json()
    assert len(body["assistant_message"]["citations"]) == 1
    assert len(body["rejected_citations"]) == 1
    assert "[S99]" not in body["assistant_message"]["content"]

    db_citations = pg_session.execute(
        select(MessageCitation).where(
            MessageCitation.message_id == uuid.UUID(body["assistant_message"]["id"])
        )
    ).scalars().all()
    assert len(db_citations) == 1


def test_provider_and_commit_failures_do_not_leave_orphaned_messages(pg_session: Session) -> None:
    embedder = ControlledSemanticEmbeddingProvider()
    doc = _seed_indexed_document(
        pg_session,
        embedder,
        filename="resilience.pdf",
        ext=".pdf",
        chunks_spec=[(1, "page:1", "Resilience", "billing resilience text")],
    )

    for exc, expected_status in [
        (LLMRateLimitError("Rate limited"), 429),
        (LLMAuthenticationError("Invalid key"), 503),
        (LLMProviderUnavailableError("Timeout"), 503),
    ]:
        client = _build_conversation_client(
            pg_session,
            llm_provider=DeterministicFakeLLMProvider(exc=exc),
        )
        conv_id = client.post(
            "/api/v1/conversations",
            json={"title": "Failure Test", "document_ids": [str(doc.id)]},
        ).json()["id"]

        res = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"question": "billing resilience"},
        )
        assert res.status_code == expected_status
        assert client.get(f"/api/v1/conversations/{conv_id}/messages").json()["total"] == 0

    # Database commit failure rolls back cleanly.
    client_ok = _build_conversation_client(
        pg_session,
        llm_provider=DeterministicFakeLLMProvider(),
    )
    conv_id = client_ok.post(
        "/api/v1/conversations",
        json={"title": "Commit Fail", "document_ids": [str(doc.id)]},
    ).json()["id"]

    with patch.object(pg_session, "commit", side_effect=SQLAlchemyError("simulated commit error")):
        res = client_ok.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"question": "billing resilience"},
        )
    assert res.status_code == 503
