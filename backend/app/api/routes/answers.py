"""Grounded answer-generation API route."""

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.answer import AnswerRequest, AnswerResponse
from app.schemas.common import ErrorResponse
from app.services.generation.answer_service import AnswerGenerationService

router = APIRouter(prefix="/answers", tags=["Answers"])


def get_answer_service(settings: Settings = Depends(get_settings)) -> AnswerGenerationService:
    """FastAPI dependency returning a configured AnswerGenerationService."""
    return AnswerGenerationService(settings=settings)


@router.post(
    "",
    response_model=AnswerResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
        status.HTTP_502_BAD_GATEWAY: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Generate a document-grounded answer with verified citations",
)
def generate_grounded_answer(
    payload: AnswerRequest,
    db: Session = Depends(get_db),
    service: AnswerGenerationService = Depends(get_answer_service),
) -> AnswerResponse:
    """Retrieve passages, generate a grounded Gemini answer, and validate every citation."""
    result = service.generate_answer(
        db=db,
        question=payload.question,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        document_ids=payload.document_ids,
    )
    return AnswerResponse.from_answer_result(result)
