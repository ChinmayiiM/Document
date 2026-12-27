"""PostgreSQL + pgvector semantic search and retrieval service."""

import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Select, and_, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import ClauseElement, Executable

from app.core.config import Settings
from app.core.exceptions import (
    DatabaseUnavailableError,
    NotFoundError,
    RequestValidationException,
)
from app.models.document import ChunkEmbedding, Document, DocumentChunk, DocumentStatus
from app.services.embedding.base import BaseEmbeddingProvider
from app.services.embedding.embedding_factory import get_embedding_provider
from app.services.retrieval.query_embedding_service import QueryEmbeddingService
from app.services.retrieval.scoring import (
    cosine_distance_to_similarity,
    similarity_to_max_cosine_distance,
)

logger = logging.getLogger(__name__)


class _ExplainStatement(Executable, ClauseElement):
    """SQLAlchemy Executable compiling a SELECT into PostgreSQL EXPLAIN (FORMAT TEXT)."""

    inherit_cache = False

    def __init__(self, statement: Select[Any]) -> None:
        self.statement = statement


@compiles(_ExplainStatement, "postgresql")
def _compile_pg_explain(element: _ExplainStatement, compiler: Any, **kw: Any) -> str:
    return "EXPLAIN (FORMAT TEXT) " + compiler.process(element.statement, **kw)


@dataclass(slots=True)
class NeighborChunk:
    """Adjacent chunk from the same document for optional context expansion."""

    chunk_id: uuid.UUID
    chunk_index: int
    text: str
    source_page_number: int | None
    source_locator: str | None


@dataclass(slots=True)
class RetrievedChunk:
    """Single ranked semantic search match with verified source metadata."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    text: str
    similarity: float
    token_count: int
    source_page_number: int | None
    source_locator: str | None
    section_title: str | None
    char_start: int | None
    char_end: int | None
    metadata: dict[str, Any] = field(default_factory=dict)
    neighbors: list[NeighborChunk] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalResult:
    """Structured result returned by semantic similarity search."""

    query: str
    results: list[RetrievedChunk]
    top_k: int
    min_similarity: float
    embedding_model: str

    @property
    def total_results(self) -> int:
        """Return total number of matched chunks."""
        return len(self.results)


class RetrievalService:
    """Execute pgvector cosine similarity search inside PostgreSQL."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedding_provider: BaseEmbeddingProvider | None = None,
        query_embedding_service: QueryEmbeddingService | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider or get_embedding_provider(settings)
        self.query_embedding_service = query_embedding_service or QueryEmbeddingService(
            settings=settings,
            embedding_provider=self.embedding_provider,
        )

    def _resolve_top_k(self, top_k: int | None) -> int:
        effective = self.settings.retrieval_top_k if top_k is None else top_k
        if effective < 1 or effective > self.settings.retrieval_max_top_k:
            raise RequestValidationException(
                f"top_k must be between 1 and {self.settings.retrieval_max_top_k}."
            )
        return effective

    def _resolve_min_similarity(self, min_similarity: float | None) -> float:
        effective = (
            self.settings.retrieval_min_score if min_similarity is None else float(min_similarity)
        )
        if effective < 0.0 or effective > 1.0:
            raise RequestValidationException("min_similarity must be between 0.0 and 1.0.")
        return effective

    def _validate_document_ids(
        self,
        db: Session,
        document_ids: Sequence[uuid.UUID] | None,
    ) -> list[uuid.UUID]:
        """Deduplicate and verify that all requested document IDs exist in PostgreSQL."""
        if not document_ids:
            return []

        unique_ids = list(dict.fromkeys(document_ids))
        if len(unique_ids) > self.settings.retrieval_max_document_ids:
            raise RequestValidationException(
                f"At most {self.settings.retrieval_max_document_ids} document_ids may be "
                "specified per search request."
            )

        try:
            existing_rows = (
                db.execute(select(Document.id).where(Document.id.in_(unique_ids))).scalars().all()
            )
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while validating search document_ids.")
            raise DatabaseUnavailableError("Failed to validate document IDs.") from exc

        existing_set = set(existing_rows)
        missing = [str(doc_id) for doc_id in unique_ids if doc_id not in existing_set]
        if missing:
            raise NotFoundError(
                "One or more requested document IDs were not found.",
                details={"missing_document_ids": missing},
            )
        return unique_ids

    def _build_search_statement(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        min_similarity: float,
        scoped_document_ids: list[uuid.UUID],
    ) -> Select[Any]:
        """Construct the parameterized PostgreSQL/pgvector cosine similarity query."""
        distance_expr = ChunkEmbedding.embedding.cosine_distance(query_vector).label(
            "cosine_distance"
        )
        max_distance = similarity_to_max_cosine_distance(min_similarity)

        stmt = (
            select(
                DocumentChunk.id.label("chunk_id"),
                DocumentChunk.document_id.label("document_id"),
                Document.original_filename.label("filename"),
                DocumentChunk.chunk_index.label("chunk_index"),
                DocumentChunk.content.label("text"),
                DocumentChunk.token_count.label("token_count"),
                DocumentChunk.source_page_number.label("source_page_number"),
                DocumentChunk.source_locator.label("source_locator"),
                DocumentChunk.section_title.label("section_title"),
                DocumentChunk.char_start.label("char_start"),
                DocumentChunk.char_end.label("char_end"),
                DocumentChunk.metadata_json.label("metadata_json"),
                distance_expr,
            )
            .select_from(ChunkEmbedding)
            .join(DocumentChunk, ChunkEmbedding.chunk_id == DocumentChunk.id)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.status == DocumentStatus.COMPLETED.value)
            .where(Document.chunk_count > 0)
            .where(ChunkEmbedding.model_name == self.embedding_provider.model_name)
            .where(ChunkEmbedding.dimensions == self.settings.embedding_dimension)
            .where(distance_expr <= max_distance)
        )

        if scoped_document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(scoped_document_ids))

        return stmt.order_by(
            distance_expr.asc(),
            DocumentChunk.chunk_index.asc(),
            DocumentChunk.id.asc(),
        ).limit(top_k)

    def _attach_neighbors(
        self,
        db: Session,
        results: list[RetrievedChunk],
        *,
        window: int,
    ) -> None:
        """Fetch adjacent chunks for all retrieved hits in a single batched query."""
        if not results or window <= 0:
            return

        conditions = []
        for hit in results:
            low = max(0, hit.chunk_index - window)
            high = hit.chunk_index + window
            conditions.append(
                and_(
                    DocumentChunk.document_id == hit.document_id,
                    DocumentChunk.chunk_index >= low,
                    DocumentChunk.chunk_index <= high,
                    DocumentChunk.chunk_index != hit.chunk_index,
                )
            )

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                DocumentChunk.source_page_number,
                DocumentChunk.source_locator,
            )
            .where(or_(*conditions))
            .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index.asc())
        )

        rows = db.execute(stmt).all()
        by_doc: dict[uuid.UUID, list[NeighborChunk]] = {}
        for row in rows:
            by_doc.setdefault(row.document_id, []).append(
                NeighborChunk(
                    chunk_id=row.id,
                    chunk_index=row.chunk_index,
                    text=row.content,
                    source_page_number=row.source_page_number,
                    source_locator=row.source_locator,
                )
            )

        for hit in results:
            candidates = by_doc.get(hit.document_id, [])
            hit.neighbors = [
                n
                for n in candidates
                if abs(n.chunk_index - hit.chunk_index) <= window and n.chunk_id != hit.chunk_id
            ]

    def search(
        self,
        db: Session,
        *,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
        include_neighbors: bool = False,
    ) -> RetrievalResult:
        """Embed a query and retrieve the top-K most relevant indexed chunks from PostgreSQL."""
        started = time.perf_counter()
        effective_top_k = self._resolve_top_k(top_k)
        effective_min_sim = self._resolve_min_similarity(min_similarity)
        self.query_embedding_service.normalize_query(query)
        scoped_ids = self._validate_document_ids(db, document_ids)

        cleaned_query, query_vector = self.query_embedding_service.embed_query(query)

        stmt = self._build_search_statement(
            query_vector=query_vector,
            top_k=effective_top_k,
            min_similarity=effective_min_sim,
            scoped_document_ids=scoped_ids,
        )

        try:
            rows = db.execute(stmt).all()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("PostgreSQL semantic search query failed.")
            raise DatabaseUnavailableError("Semantic search query failed.") from exc

        seen_chunk_ids: set[uuid.UUID] = set()
        results: list[RetrievedChunk] = []

        for row in rows:
            if row.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(row.chunk_id)

            similarity = cosine_distance_to_similarity(float(row.cosine_distance))
            if similarity < effective_min_sim:
                continue

            results.append(
                RetrievedChunk(
                    chunk_id=row.chunk_id,
                    document_id=row.document_id,
                    filename=row.filename,
                    chunk_index=row.chunk_index,
                    text=row.text,
                    similarity=similarity,
                    token_count=row.token_count,
                    source_page_number=row.source_page_number,
                    source_locator=row.source_locator,
                    section_title=row.section_title,
                    char_start=row.char_start,
                    char_end=row.char_end,
                    metadata=dict(row.metadata_json or {}),
                )
            )

        if include_neighbors and results and self.settings.retrieval_neighbor_window > 0:
            try:
                self._attach_neighbors(
                    db,
                    results,
                    window=self.settings.retrieval_neighbor_window,
                )
            except SQLAlchemyError as exc:
                db.rollback()
                logger.exception("Failed to fetch neighboring chunks for search results.")
                raise DatabaseUnavailableError("Failed to fetch neighboring context.") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "Semantic search completed (results=%d, top_k=%d, min_sim=%.3f, "
            "scoped_docs=%d, query_len=%d, neighbors=%s, elapsed_ms=%.2f)",
            len(results),
            effective_top_k,
            effective_min_sim,
            len(scoped_ids),
            len(cleaned_query),
            include_neighbors,
            elapsed_ms,
        )

        return RetrievalResult(
            query=cleaned_query,
            results=results,
            top_k=effective_top_k,
            min_similarity=effective_min_sim,
            embedding_model=self.embedding_provider.model_name,
        )

    def explain_search_query(
        self,
        db: Session,
        *,
        query_vector: list[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
        scoped_document_ids: list[uuid.UUID] | None = None,
    ) -> list[str]:
        """Return PostgreSQL EXPLAIN plan lines using parameterized SQLAlchemy compilation."""
        stmt = self._build_search_statement(
            query_vector=query_vector,
            top_k=top_k,
            min_similarity=min_similarity,
            scoped_document_ids=scoped_document_ids or [],
        )
        rows = db.execute(_ExplainStatement(stmt)).all()
        return [str(r[0]) for r in rows]
