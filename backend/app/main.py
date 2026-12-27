"""FastAPI application factory, lifecycle hooks, and global error handlers."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.router import build_api_v1_router
from app.api.routes.health import router as health_router
from app.core.config import Settings, get_settings
from app.core.exceptions import AppException
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.schemas.common import ErrorResponse
from app.services.generation.provider_factory import close_all_llm_providers

logger = logging.getLogger(__name__)


def _register_exception_handlers(app: FastAPI) -> None:
    """Register uniform JSON error handlers without exposing stack traces."""

    @app.exception_handler(AppException)
    async def handle_app_exception(_request: Request, exc: AppException) -> JSONResponse:
        payload = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            error_code="validation_error",
            message="Request validation failed.",
            details={"errors": sanitized_errors},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="http_error",
            message=str(exc.detail) if exc.detail else "HTTP request failed.",
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception during request processing: %s", type(exc).__name__)
        payload = ErrorResponse(
            error_code="internal_error",
            message="An unexpected internal error occurred.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Instantiate and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    custom_engine = create_db_engine(resolved_settings) if settings is not None else None

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        resolved_settings.storage_path.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Starting %s v%s (env=%s, storage=%s)",
            resolved_settings.app_name,
            resolved_settings.app_version,
            resolved_settings.app_env,
            resolved_settings.storage_path,
        )
        try:
            yield
        finally:
            close_all_llm_providers()
            if custom_engine is not None:
                custom_engine.dispose()
            logger.info("Shutting down %s", resolved_settings.app_name)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    if custom_engine is not None:
        app.state.session_factory = create_session_factory(custom_engine)
        app.dependency_overrides[get_settings] = lambda: resolved_settings

    if resolved_settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_origin_list,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    _register_exception_handlers(app)

    @app.get("/", tags=["Root"], summary="Service metadata")
    def root() -> dict[str, str]:
        return {
            "service": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "status": "ok",
        }

    app.include_router(health_router)
    app.include_router(build_api_v1_router(resolved_settings))

    return app


app = create_app()
