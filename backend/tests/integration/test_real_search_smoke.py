"""Optional real-model end-to-end semantic search smoke test.

Skipped by default in fast/offline runs. Enable with:
    RUN_REAL_EMBEDDING_TESTS=1 pytest tests/integration/test_real_search_smoke.py -v
"""

import os
import uuid

import pytest
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.document import (
    ChunkEmbedding,
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
)
from app.services.embedding.sentence_transformer_provider import (
    SentenceTransformerEmbeddingProvider,
)
from app.services.retrieval.retrieval_service import RetrievalService


@pytest.mark.skipif(
    os.environ.get("RUN_REAL_EMBEDDING_TESTS") != "1",
    reason="Set RUN_REAL_EMBEDDING_TESTS=1 to run the real semantic search smoke test.",
)
def test_real_model_semantic_search_ranks_matching_passage_first(pg_session: Session) -> None:
    """Indexes real passages with all-MiniLM-L6-v2 and verifies semantic ranking in PostgreSQL."""
    settings = Settings(_env_file=None, retrieval_min_score=0.1)
    provider = SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model,
        expected_dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        normalize_embeddings=settings.embedding_normalize,
        device=settings.embedding_device,
    )

    passages = [
        (1, "page:1", "Customers may request a full refund within 30 calendar days of purchase."),
        (2, "page:2", "The PostgreSQL database runs inside a Docker container on port 5432."),
        (3, "page:3", "Photosynthesis converts sunlight into chemical energy inside plant leaves."),
    ]

    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        original_filename="smoke_test.pdf",
        stored_filename=f"{doc_id}.pdf",
        storage_path=f"originals/{doc_id}/{doc_id}.pdf",
        mime_type="application/pdf",
        file_extension=".pdf",
        file_size_bytes=512,
        checksum_sha256="a" * 64,
        status=DocumentStatus.COMPLETED.value,
        page_count=len(passages),
        chunk_count=len(passages),
        metadata_json={},
    )
    pg_session.add(doc)
    pg_session.flush()

    vectors = provider.embed_texts([p[2] for p in passages])
    for idx, ((page_num, locator, content), vec) in enumerate(zip(passages, vectors, strict=True)):
        page = DocumentPage(
            document_id=doc.id,
            page_number=page_num,
            source_page_number=page_num,
            source_locator=locator,
            raw_text=content,
            cleaned_text=content,
            char_count=len(content),
            extraction_method="pymupdf",
        )
        pg_session.add(page)
        pg_session.flush()

        chunk = DocumentChunk(
            document_id=doc.id,
            page_id=page.id,
            chunk_index=idx,
            content=content,
            token_count=len(content.split()),
            page_start=page_num,
            page_end=page_num,
            source_page_number=page_num,
            source_locator=locator,
            char_start=0,
            char_end=len(content),
            metadata_json={},
        )
        pg_session.add(chunk)
        pg_session.flush()

        pg_session.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                model_name=provider.model_name,
                dimensions=provider.expected_dimension,
                embedding=vec,
            )
        )
    pg_session.flush()

    service = RetrievalService(settings=settings, embedding_provider=provider)
    result = service.search(
        pg_session,
        query="How many days do buyers have to get their money back?",
        top_k=3,
        min_similarity=0.1,
        document_ids=[doc.id],
    )

    assert result.total_results >= 1
    assert result.results[0].source_page_number == 1
    assert "refund" in result.results[0].text.lower()
    if result.total_results > 1:
        assert result.results[0].similarity > result.results[1].similarity
