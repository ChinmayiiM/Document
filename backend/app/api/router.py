"""Versioned API router aggregation."""

from fastapi import APIRouter

from app.api.routes.answers import router as answers_router
from app.api.routes.conversations import router as conversations_router
from app.api.routes.documents import router as documents_router
from app.api.routes.search import router as search_router
from app.core.config import Settings


def build_api_v1_router(settings: Settings) -> APIRouter:
    """Create the versioned /api/v1 router."""
    router = APIRouter(prefix=settings.api_v1_prefix)
    router.include_router(documents_router)
    router.include_router(search_router)
    router.include_router(answers_router)
    router.include_router(conversations_router)
    return router
