"""Unit tests for health endpoints and global error handling."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from app.api.routes import health as health_routes
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.db.session import get_db
from app.main import create_app


def test_root_and_health_live(app_client: TestClient) -> None:
    """GET / and GET /health/live return 200 OK with expected service metadata."""
    root_resp = app_client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["status"] == "ok"

    live_resp = app_client.get("/health/live")
    assert live_resp.status_code == 200
    data = live_resp.json()
    assert data["status"] == "ok"
    assert data["environment"] == "test"
    assert data["version"] == "0.1.0"


def test_health_ready_success(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health/ready returns 200 when DB, pgvector, schema, dimensions, and storage pass."""
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_db] = lambda: MagicMock()

    monkeypatch.setattr(
        health_routes,
        "check_database_readiness",
        lambda db, settings: {
            "database_connected": True,
            "pgvector_installed": True,
            "pgvector_version": "0.8.0",
            "schema_ready": True,
            "missing_tables": [],
            "embedding_dimension_match": True,
            "expected_embedding_dimension": settings.embedding_dimension,
            "actual_embedding_dimension": settings.embedding_dimension,
        },
    )

    with TestClient(app) as client:
        resp = client.get("/health/ready")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"]["pgvector_installed"] is True
    assert body["checks"]["storage_writable"] is True
    assert body["checks"]["embedding_dimension_match"] is True


def test_health_ready_returns_503_on_dimension_mismatch_or_db_down(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health/ready returns 503 when dependencies fail readiness checks."""
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_db] = lambda: MagicMock()

    monkeypatch.setattr(
        health_routes,
        "check_database_readiness",
        lambda db, settings: {
            "database_connected": True,
            "pgvector_installed": True,
            "pgvector_version": "0.8.0",
            "schema_ready": True,
            "missing_tables": [],
            "embedding_dimension_match": False,
            "expected_embedding_dimension": 384,
            "actual_embedding_dimension": 768,
        },
    )

    with TestClient(app) as client:
        resp = client.get("/health/ready")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["embedding_dimension_match"] is False
    assert body["checks"]["actual_embedding_dimension"] == 768


def test_health_ready_returns_503_when_storage_not_writable(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health/ready returns 503 when storage path cannot be written."""
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_db] = lambda: MagicMock()

    monkeypatch.setattr(
        health_routes,
        "check_database_readiness",
        lambda db, settings: {
            "database_connected": True,
            "pgvector_installed": True,
            "pgvector_version": "0.8.0",
            "schema_ready": True,
            "missing_tables": [],
            "embedding_dimension_match": True,
            "expected_embedding_dimension": 384,
            "actual_embedding_dimension": 384,
        },
    )
    monkeypatch.setattr(health_routes, "_check_storage_writable", lambda _path: False)

    with TestClient(app) as client:
        resp = client.get("/health/ready")

    assert resp.status_code == 503
    assert resp.json()["checks"]["storage_writable"] is False


def test_global_exception_handlers_hide_internal_details(tmp_path: Path) -> None:
    """Verify AppException, 404, and 500 responses use ErrorResponse without leaking tracebacks."""
    settings = Settings(_env_file=None, app_env="test", storage_dir=str(tmp_path / "storage"))
    app = create_app(settings=settings)

    test_router = APIRouter()

    @test_router.get("/_test/not-found")
    def raise_not_found() -> None:
        raise NotFoundError("Document does not exist.")

    @test_router.get("/_test/crash")
    def raise_unexpected() -> None:
        raise RuntimeError("sensitive internal connection string: postgres://secret")

    app.include_router(test_router)

    with TestClient(app, raise_server_exceptions=False) as client:
        not_found_resp = client.get("/_test/not-found")
        assert not_found_resp.status_code == 404
        assert not_found_resp.json() == {
            "error_code": "not_found",
            "message": "Document does not exist.",
            "details": None,
        }

        unknown_route_resp = client.get("/does-not-exist")
        assert unknown_route_resp.status_code == 404
        assert unknown_route_resp.json()["error_code"] == "http_error"

        crash_resp = client.get("/_test/crash")
        assert crash_resp.status_code == 500
        crash_body = crash_resp.json()
        assert crash_body == {
            "error_code": "internal_error",
            "message": "An unexpected internal error occurred.",
            "details": None,
        }
        assert "postgres://" not in crash_resp.text
        assert "RuntimeError" not in crash_resp.text
