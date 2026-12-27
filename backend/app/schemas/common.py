"""Shared API schemas for health checks and standardized error payloads."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Consistent error envelope returned by all API exception handlers."""

    error_code: str = Field(..., description="Machine-readable error identifier.")
    message: str = Field(..., description="Human-readable error description.")
    details: dict[str, Any] | None = Field(
        default=None,
        description="Optional structured context for validation or error diagnostics.",
    )


class LivenessResponse(BaseModel):
    """Liveness probe response indicating the API process is running."""

    status: Literal["ok"] = "ok"
    service: str
    version: str
    environment: str


class ReadinessChecks(BaseModel):
    """Detailed dependency checks for application readiness."""

    database_connected: bool
    pgvector_installed: bool
    pgvector_version: str | None = None
    schema_ready: bool
    missing_tables: list[str] = Field(default_factory=list)
    embedding_dimension_match: bool
    expected_embedding_dimension: int
    actual_embedding_dimension: int | None = None
    storage_writable: bool


class ReadinessResponse(BaseModel):
    """Readiness probe response indicating whether dependencies are healthy."""

    status: Literal["ready", "not_ready"]
    checks: ReadinessChecks
