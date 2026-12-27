"""Semantic search and retrieval API route."""

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.common import ErrorResponse
from app.schemas.search import SearchRequest, SearchResponse
from app.services.retrieval.retrieval_service import RetrievalService

router = APIRouter(prefix="/search", tags=["Search"])


def get_retrieval_service(settings: Settings = Depends(get_settings)) -> RetrievalService:
    """FastAPI dependency returning a configured RetrievalService."""
    return RetrievalService(settings=settings)


@router.post(
    "",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Semantic similarity search across indexed document chunks",
)
def semantic_search(
    payload: SearchRequest,
    db: Session = Depends(get_db),
    service: RetrievalService = Depends(get_retrieval_service),
) -> SearchResponse:
    """Embed a query and return top-K relevant source passages with citation metadata."""
    result = service.search(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        document_ids=payload.document_ids,
        include_neighbors=payload.include_neighbors,
    )
    return SearchResponse.from_retrieval_result(result)
