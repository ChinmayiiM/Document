"""Database engine, session factory, and readiness diagnostics."""

import logging
import re
from collections.abc import Generator
from functools import lru_cache

from fastapi import Request
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

REQUIRED_TABLES = (
    "documents",
    "document_pages",
    "document_chunks",
    "chunk_embeddings",
    "conversations",
    "conversation_documents",
    "messages",
    "message_citations",
)

_VECTOR_DIM_PATTERN = re.compile(r"^vector\((\d+)\)$")


def create_db_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy engine configured for PostgreSQL."""
    return create_engine(
        settings.sqlalchemy_database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,
        echo=settings.db_echo,
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return cached singleton SQLAlchemy engine."""
    return create_db_engine(get_settings())


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy session factory bound to the given engine."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return cached SQLAlchemy session factory."""
    return create_session_factory(get_engine())


def get_db(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency that yields a scoped database session."""
    session_factory = getattr(request.app.state, "session_factory", None) or get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def check_database_readiness(db: Session, settings: Settings) -> dict[str, object]:
    """Verify DB connectivity, pgvector extension, schema tables, and vector dimension."""
    checks: dict[str, object] = {
        "database_connected": False,
        "pgvector_installed": False,
        "pgvector_version": None,
        "schema_ready": False,
        "missing_tables": [],
        "embedding_dimension_match": False,
        "expected_embedding_dimension": settings.embedding_dimension,
        "actual_embedding_dimension": None,
    }

    try:
        db.execute(text("SELECT 1"))
        checks["database_connected"] = True

        ext_version = db.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
        if ext_version is None:
            return checks
        checks["pgvector_installed"] = True
        checks["pgvector_version"] = str(ext_version)

        missing: list[str] = []
        for table_name in REQUIRED_TABLES:
            regclass = db.execute(
                text("SELECT to_regclass(:qualified_name)"),
                {"qualified_name": f"public.{table_name}"},
            ).scalar_one_or_none()
            if regclass is None:
                missing.append(table_name)
        checks["missing_tables"] = missing
        checks["schema_ready"] = len(missing) == 0

        if checks["schema_ready"]:
            vector_type = db.execute(
                text(
                    """
                    SELECT format_type(a.atttypid, a.atttypmod)
                    FROM pg_attribute a
                    JOIN pg_class c ON a.attrelid = c.oid
                    JOIN pg_namespace n ON c.relnamespace = n.oid
                    WHERE n.nspname = 'public'
                      AND c.relname = 'chunk_embeddings'
                      AND a.attname = 'embedding'
                      AND NOT a.attisdropped
                    """
                )
            ).scalar_one_or_none()
            if isinstance(vector_type, str):
                match = _VECTOR_DIM_PATTERN.match(vector_type.strip())
                if match:
                    actual_dim = int(match.group(1))
                    checks["actual_embedding_dimension"] = actual_dim
                    checks["embedding_dimension_match"] = (
                        actual_dim == settings.embedding_dimension
                    )
    except SQLAlchemyError:
        logger.exception("Database readiness check failed.")
        return checks

    return checks
