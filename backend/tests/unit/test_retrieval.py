"""Unit tests for Phase 4 semantic search, query embedding, scoring, and schemas."""

import math
import uuid
from collections.abc import Sequence
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from app.api.routes.search import get_retrieval_service
from app.core.config import Settings
from app.core.exceptions import (
    DatabaseUnavailableError,
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    NotFoundError,
    RequestValidationException,
)
from app.db.session import get_db
from app.main import create_app
from app.schemas.search import SearchRequest, SearchResponse
from app.services.embedding.base import BaseEmbeddingProvider
from app.services.retrieval.query_embedding_service import QueryEmbeddingService
from app.services.retrieval.retrieval_service import (
    NeighborChunk,
    RetrievalResult,
    RetrievalService,
    RetrievedChunk,
    _ExplainStatement,
)
from app.services.retrieval.scoring import (
    cosine_distance_to_similarity,
    similarity_to_max_cosine_distance,
)


class StubEmbeddingProvider(BaseEmbeddingProvider):
    """Configurable stub embedding provider for unit testing QueryEmbeddingService."""

    def __init__(
        self,
        *,
        vectors: list[list[float]] | None = None,
        dimension: int = 384,
        normalize_embeddings: bool = True,
        exc: Exception | None = None,
    ) -> None:
        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.expected_dimension = dimension
        self.batch_size = 32
        self.normalize_embeddings = normalize_embeddings
        self._vectors = vectors
        self._exc = exc
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._exc is not None:
            raise self._exc
        if self._vectors is not None:
            return self._vectors
        vec = [0.0] * self.expected_dimension
        vec[0] = 1.0
        return [vec for _ in texts]


# ---------------------------------------------------------------------------
# Scoring conversion tests
# ---------------------------------------------------------------------------


def test_cosine_distance_to_similarity_standard_values() -> None:
    """Converts pgvector cosine distance [0, 2] to cosine similarity [1, -1]."""
    assert cosine_distance_to_similarity(0.0) == 1.0
    assert cosine_distance_to_similarity(0.25) == 0.75
    assert cosine_distance_to_similarity(1.0) == 0.0
    assert cosine_distance_to_similarity(2.0) == -1.0


def test_cosine_distance_to_similarity_clamps_floating_point_drift() -> None:
    """Clamps minor floating-point overshoot into [-1.0, 1.0]."""
    assert cosine_distance_to_similarity(-1e-9) == 1.0
    assert cosine_distance_to_similarity(2.0 + 1e-9) == -1.0


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_cosine_distance_to_similarity_rejects_non_finite(bad_value: float) -> None:
    """Rejects NaN and infinite distances."""
    with pytest.raises(ValueError, match="finite"):
        cosine_distance_to_similarity(bad_value)


def test_similarity_to_max_cosine_distance_conversion_and_bounds() -> None:
    """Converts minimum similarity threshold to maximum allowed cosine distance."""
    assert similarity_to_max_cosine_distance(1.0) == pytest.approx(0.0)
    assert similarity_to_max_cosine_distance(0.2) == pytest.approx(0.8)
    assert similarity_to_max_cosine_distance(0.0) == pytest.approx(1.0)
    assert similarity_to_max_cosine_distance(-1.0) == pytest.approx(2.0)

    with pytest.raises(ValueError, match="min_similarity"):
        similarity_to_max_cosine_distance(1.1)
    with pytest.raises(ValueError, match="min_similarity"):
        similarity_to_max_cosine_distance(math.nan)


# ---------------------------------------------------------------------------
# Retrieval configuration validation
# ---------------------------------------------------------------------------


def test_retrieval_settings_defaults_and_validation() -> None:
    """Verifies retrieval defaults and ensures retrieval_top_k <= retrieval_max_top_k."""
    defaults = Settings(_env_file=None)
    assert defaults.retrieval_top_k == 5
    assert defaults.retrieval_max_top_k == 20
    assert defaults.retrieval_min_score == pytest.approx(0.2)
    assert defaults.retrieval_max_query_length == 2000
    assert defaults.retrieval_max_document_ids == 50
    assert defaults.retrieval_neighbor_window == 1

    with pytest.raises(ValidationError, match="retrieval_top_k"):
        Settings(_env_file=None, retrieval_top_k=25, retrieval_max_top_k=10)


# ---------------------------------------------------------------------------
# QueryEmbeddingService unit tests
# ---------------------------------------------------------------------------


def test_query_embedding_generates_validated_384d_vector() -> None:
    """Trims query text and returns a normalized 384-d vector from the shared provider."""
    settings = Settings(_env_file=None)
    provider = StubEmbeddingProvider()
    service = QueryEmbeddingService(settings=settings, embedding_provider=provider)

    cleaned, vector = service.embed_query("  What is the refund policy?  ")

    assert cleaned == "What is the refund policy?"
    assert provider.calls == [["What is the refund policy?"]]
    assert len(vector) == 384
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, abs_tol=1e-6)


@pytest.mark.parametrize("raw_query", ["", "   ", "\t\n"])
def test_query_embedding_rejects_empty_or_whitespace_query(raw_query: str) -> None:
    """Rejects empty or whitespace-only search queries before invoking the model."""
    settings = Settings(_env_file=None)
    provider = StubEmbeddingProvider()
    service = QueryEmbeddingService(settings=settings, embedding_provider=provider)

    with pytest.raises(RequestValidationException, match="cannot be empty"):
        service.embed_query(raw_query)
    assert provider.calls == []


def test_query_embedding_rejects_excessively_long_query() -> None:
    """Rejects queries exceeding retrieval_max_query_length."""
    settings = Settings(_env_file=None, retrieval_max_query_length=50)
    provider = StubEmbeddingProvider()
    service = QueryEmbeddingService(settings=settings, embedding_provider=provider)

    with pytest.raises(RequestValidationException, match="maximum length"):
        service.embed_query("a" * 51)
    assert provider.calls == []


def test_query_embedding_reuses_shared_provider_factory() -> None:
    """Uses get_embedding_provider without instantiating a second embedding model."""
    settings = Settings(_env_file=None)
    shared_provider = StubEmbeddingProvider()

    with patch(
        "app.services.retrieval.query_embedding_service.get_embedding_provider",
        return_value=shared_provider,
    ) as mock_factory:
        svc_a = QueryEmbeddingService(settings=settings)
        svc_b = QueryEmbeddingService(settings=settings)

    assert svc_a.embedding_provider is shared_provider
    assert svc_b.embedding_provider is shared_provider
    assert mock_factory.call_count == 2


def test_query_embedding_rejects_dimension_mismatch() -> None:
    """Raises EmbeddingDimensionMismatchError when vector dimension != 384."""
    settings = Settings(_env_file=None, embedding_dimension=384)
    provider = StubEmbeddingProvider(vectors=[[0.5] * 128])
    service = QueryEmbeddingService(settings=settings, embedding_provider=provider)

    with pytest.raises(EmbeddingDimensionMismatchError):
        service.embed_query("valid query")


def test_query_embedding_rejects_zero_norm_and_non_finite_vectors() -> None:
    """Rejects zero-norm and NaN vectors."""
    settings = Settings(_env_file=None, embedding_dimension=384)

    zero_provider = StubEmbeddingProvider(vectors=[[0.0] * 384])
    with pytest.raises(EmbeddingError, match="zero or non-finite"):
        QueryEmbeddingService(settings=settings, embedding_provider=zero_provider).embed_query(
            "test query"
        )

    nan_vec = [0.0] * 384
    nan_vec[0] = math.nan
    nan_provider = StubEmbeddingProvider(vectors=[nan_vec])
    with pytest.raises(EmbeddingError):
        QueryEmbeddingService(settings=settings, embedding_provider=nan_provider).embed_query(
            "test query"
        )


def test_query_embedding_renormalizes_unnormalized_vector() -> None:
    """Normalizes vectors to unit length when normalize_embeddings=True."""
    settings = Settings(_env_file=None, embedding_dimension=384)
    raw = [0.0] * 384
    raw[0] = 3.0
    raw[1] = 4.0
    provider = StubEmbeddingProvider(vectors=[raw], normalize_embeddings=True)
    service = QueryEmbeddingService(settings=settings, embedding_provider=provider)

    _, vector = service.embed_query("normalize me")
    assert vector[0] == pytest.approx(0.6)
    assert vector[1] == pytest.approx(0.8)


def test_query_embedding_wraps_unexpected_provider_error_safely() -> None:
    """Sanitizes unexpected runtime exceptions into EmbeddingError."""
    settings = Settings(_env_file=None)
    provider = StubEmbeddingProvider(exc=RuntimeError("internal secret traceback"))
    service = QueryEmbeddingService(settings=settings, embedding_provider=provider)

    with pytest.raises(EmbeddingError, match="Failed to generate embedding"):
        service.embed_query("test query")


# ---------------------------------------------------------------------------
# Schema & serialization tests
# ---------------------------------------------------------------------------


def test_search_request_schema_validation() -> None:
    """Validates query stripping, extra fields rejection, and numeric bounds."""
    req = SearchRequest(query="  quarterly revenue  ", top_k=5, min_similarity=0.35)
    assert req.query == "quarterly revenue"
    assert req.document_ids == []
    assert req.include_neighbors is False

    with pytest.raises(ValidationError):
        SearchRequest(query="   ")

    with pytest.raises(ValidationError):
        SearchRequest(query="valid", top_k=0)

    with pytest.raises(ValidationError):
        SearchRequest(query="valid", min_similarity=1.5)

    with pytest.raises(ValidationError):
        SearchRequest(query="valid", unknown_field="nope")


def test_search_response_serialization_preserves_pdf_and_docx_metadata() -> None:
    """Preserves PDF 1-based page numbers, DOCX null page numbers, locators, and neighbors."""
    doc_pdf_id = uuid.uuid4()
    doc_docx_id = uuid.uuid4()
    chunk_pdf_id = uuid.uuid4()
    chunk_docx_id = uuid.uuid4()
    neighbor_id = uuid.uuid4()

    result = RetrievalResult(
        query="termination clause",
        results=[
            RetrievedChunk(
                chunk_id=chunk_pdf_id,
                document_id=doc_pdf_id,
                filename="contract.pdf",
                chunk_index=2,
                text="Either party may terminate with 30 days notice.",
                similarity=0.912345,
                token_count=11,
                source_page_number=4,
                source_locator="page:4",
                section_title=None,
                char_start=120,
                char_end=167,
                metadata={"source_type": "pdf"},
                neighbors=[
                    NeighborChunk(
                        chunk_id=neighbor_id,
                        chunk_index=3,
                        text="Notice must be delivered in writing.",
                        source_page_number=4,
                        source_locator="page:4",
                    )
                ],
            ),
            RetrievedChunk(
                chunk_id=chunk_docx_id,
                document_id=doc_docx_id,
                filename="handbook.docx",
                chunk_index=0,
                text="Standard offboarding steps.",
                similarity=0.654321,
                token_count=5,
                source_page_number=None,
                source_locator="section:1:paragraphs:0-2",
                section_title="Offboarding",
                char_start=0,
                char_end=27,
                metadata={"source_type": "docx"},
            ),
        ],
        top_k=5,
        min_similarity=0.2,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )

    payload = SearchResponse.from_retrieval_result(result).model_dump(mode="json")

    assert payload["query"] == "termination clause"
    assert payload["total_results"] == 2
    assert payload["top_k"] == 5
    assert payload["min_similarity"] == 0.2
    assert payload["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"

    pdf_hit = payload["results"][0]
    assert pdf_hit["source_page_number"] == 4
    assert pdf_hit["source_locator"] == "page:4"
    assert len(pdf_hit["neighbors"]) == 1
    assert pdf_hit["neighbors"][0]["chunk_index"] == 3

    docx_hit = payload["results"][1]
    assert docx_hit["source_page_number"] is None
    assert docx_hit["source_locator"] == "section:1:paragraphs:0-2"
    assert docx_hit["section_title"] == "Offboarding"
    assert docx_hit["neighbors"] == []


# ---------------------------------------------------------------------------
# RetrievalService bounds & FastAPI route contract tests
# ---------------------------------------------------------------------------


def test_retrieval_service_enforces_top_k_and_max_document_ids() -> None:
    """Rejects top_k > retrieval_max_top_k and excessive document_ids counts."""
    settings = Settings(
        _env_file=None,
        retrieval_top_k=5,
        retrieval_max_top_k=10,
        retrieval_max_document_ids=2,
    )
    service = RetrievalService(settings=settings, embedding_provider=StubEmbeddingProvider())
    dummy_db = MagicMock()

    with pytest.raises(RequestValidationException, match="top_k"):
        service.search(dummy_db, query="valid query", top_k=11)

    with pytest.raises(RequestValidationException, match="At most 2 document_ids"):
        service.search(
            dummy_db,
            query="valid query",
            document_ids=[uuid.uuid4(), uuid.uuid4(), uuid.uuid4()],
        )


def test_search_endpoint_contract_and_error_mapping(test_settings: Settings) -> None:
    """Verifies POST /api/v1/search 200, 404, 422, and 503 responses via TestClient."""
    app = create_app(settings=test_settings)
    mock_service = MagicMock(spec=RetrievalService)
    mock_db = MagicMock()

    def _override_db():
        yield mock_db

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_retrieval_service] = lambda: mock_service

    client = TestClient(app, raise_server_exceptions=False)

    # 1. Valid 200 response
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    mock_service.search.return_value = RetrievalResult(
        query="architecture overview",
        results=[
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                filename="design.pdf",
                chunk_index=0,
                text="System uses PostgreSQL and pgvector.",
                similarity=0.88,
                token_count=8,
                source_page_number=1,
                source_locator="page:1",
                section_title=None,
                char_start=0,
                char_end=36,
            )
        ],
        top_k=5,
        min_similarity=0.2,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    resp = client.post("/api/v1/search", json={"query": "architecture overview"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 1
    assert body["results"][0]["filename"] == "design.pdf"
    assert body["results"][0]["source_page_number"] == 1

    # 2. Invalid UUID -> 422
    bad_uuid = client.post(
        "/api/v1/search",
        json={"query": "hello", "document_ids": ["not-a-uuid"]},
    )
    assert bad_uuid.status_code == 422

    # 3. Empty query -> 422
    empty_q = client.post("/api/v1/search", json={"query": "   "})
    assert empty_q.status_code == 422

    # 4. Nonexistent document_id -> 404
    mock_service.search.side_effect = NotFoundError(
        "One or more requested document IDs were not found.",
        details={"missing_document_ids": [str(uuid.uuid4())]},
    )
    not_found = client.post(
        "/api/v1/search",
        json={"query": "hello", "document_ids": [str(uuid.uuid4())]},
    )
    assert not_found.status_code == 404
    assert not_found.json()["error_code"] == "not_found"

    # 5. Database failure -> sanitized 503
    mock_service.search.side_effect = DatabaseUnavailableError("Semantic search query failed.")
    db_err = client.post("/api/v1/search", json={"query": "hello"})
    assert db_err.status_code == 503
    assert db_err.json()["error_code"] == "database_unavailable"

    # 6. Embedding failure -> sanitized 500
    mock_service.search.side_effect = EmbeddingError(
        "Failed to generate embedding for search query."
    )
    emb_err = client.post("/api/v1/search", json={"query": "hello"})
    assert emb_err.status_code == 500
    assert emb_err.json()["error_code"] == "embedding_error"


def test_explain_statement_preserves_postgresql_param_binding_without_doubled_percent() -> None:
    """Regression test: EXPLAIN compiles with valid %(param)s placeholders, never %%(param)s."""
    settings = Settings(_env_file=None)
    service = RetrievalService(settings=settings, embedding_provider=StubEmbeddingProvider())
    query_vec = [0.0] * 384
    query_vec[0] = 1.0
    doc_id = uuid.uuid4()

    stmt = service._build_search_statement(
        query_vector=query_vec,
        top_k=5,
        min_similarity=0.2,
        scoped_document_ids=[doc_id],
    )
    compiled = _ExplainStatement(stmt).compile(dialect=postgresql.dialect())
    sql_text = str(compiled)

    assert sql_text.startswith("EXPLAIN (FORMAT TEXT) SELECT ")
    assert "%%(" not in sql_text
    assert "%(" in sql_text
    assert str(doc_id) not in sql_text
    assert any(val == query_vec for val in compiled.params.values())
