"""Pytest configuration and shared fixtures."""

import os
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated application settings pointing to a temporary storage directory."""
    return Settings(
        _env_file=None,
        app_env="test",
        debug=False,
        storage_dir=str(tmp_path / "storage"),
        database_url=os.environ.get(
            "TEST_DATABASE_URL",
            "postgresql+psycopg2://docqa:docqa_dev_password@localhost:5432/docqa",
        ),
    )


@pytest.fixture
def app_client(test_settings: Settings) -> Generator[TestClient, None, None]:
    """Create a FastAPI TestClient using isolated test settings."""
    app = create_app(settings=test_settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _resolve_integration_db_url() -> str | None:
    """Return integration test database URL if explicitly set or reachable."""
    from app.core.config import get_settings

    explicit_url = os.environ.get("INTEGRATION_DATABASE_URL") or os.environ.get("DATABASE_URL")
    candidate_url = explicit_url or get_settings().sqlalchemy_database_url
    try:
        probe_engine = create_engine(
            candidate_url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 2},
        )
        with probe_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        probe_engine.dispose()
        return candidate_url
    except Exception:
        return None


@pytest.fixture(scope="session")
def pg_engine() -> Generator[Engine, None, None]:
    """Provide a live PostgreSQL+pgvector SQLAlchemy engine for integration tests."""
    db_url = _resolve_integration_db_url()
    if db_url is None:
        pytest.skip("PostgreSQL integration database is not reachable.")
    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def pg_session(pg_engine: Engine) -> Generator[Session, None, None]:
    """Provide a transactional PostgreSQL session that rolls back after each test."""
    connection = pg_engine.connect()
    transaction = connection.begin()
    SessionLocal = sessionmaker(
        bind=connection,
        autoflush=False,
        autocommit=False,
        join_transaction_mode="create_savepoint",
    )
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()
