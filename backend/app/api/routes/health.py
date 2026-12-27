"""Health and readiness probe endpoints."""

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import check_database_readiness, get_db
from app.schemas.common import LivenessResponse, ReadinessChecks, ReadinessResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["Health"])


def _check_storage_writable(storage_path: Path) -> bool:
    """Verify the local document storage directory exists and is writable."""
    try:
        storage_path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".healthcheck_",
            dir=storage_path,
            delete=True,
        ) as probe_file:
            probe_file.write(b"ok")
            probe_file.flush()
        return True
    except OSError:
        logger.exception("Storage directory readiness check failed for %s", storage_path)
        return False


@router.get(
    "/live",
    response_model=LivenessResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness probe",
)
def health_live(settings: Settings = Depends(get_settings)) -> LivenessResponse:
    """Return 200 OK when the FastAPI application process is alive."""
    return LivenessResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        status.HTTP_200_OK: {"model": ReadinessResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse},
    },
    summary="Readiness probe",
)
def health_ready(
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse:
    """Verify PostgreSQL, pgvector, schema migrations, vector dimension, and storage."""
    db_checks = check_database_readiness(db=db, settings=settings)
    storage_writable = _check_storage_writable(settings.storage_path)

    checks = ReadinessChecks(
        database_connected=bool(db_checks["database_connected"]),
        pgvector_installed=bool(db_checks["pgvector_installed"]),
        pgvector_version=(
            str(db_checks["pgvector_version"])
            if db_checks["pgvector_version"] is not None
            else None
        ),
        schema_ready=bool(db_checks["schema_ready"]),
        missing_tables=list(db_checks["missing_tables"]),  # type: ignore[arg-type]
        embedding_dimension_match=bool(db_checks["embedding_dimension_match"]),
        expected_embedding_dimension=int(db_checks["expected_embedding_dimension"]),  # type: ignore[arg-type]
        actual_embedding_dimension=(
            int(db_checks["actual_embedding_dimension"])  # type: ignore[arg-type]
            if db_checks["actual_embedding_dimension"] is not None
            else None
        ),
        storage_writable=storage_writable,
    )

    is_ready = (
        checks.database_connected
        and checks.pgvector_installed
        and checks.schema_ready
        and checks.embedding_dimension_match
        and checks.storage_writable
    )

    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(status="not_ready", checks=checks)

    return ReadinessResponse(status="ready", checks=checks)
