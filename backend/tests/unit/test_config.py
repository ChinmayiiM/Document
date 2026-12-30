"""Unit tests for application configuration and environment parsing."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_defaults() -> None:
    """Verify default configuration aligns with project specifications."""
    settings = Settings(_env_file=None)

    assert settings.app_name == "Document Q&A with Citations"
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.chunk_size_tokens == 800
    assert settings.chunk_overlap_tokens == 120
    assert settings.embedding_dimension == 384
    assert settings.retrieval_top_k == 5
    assert settings.allowed_extension_set == {".pdf", ".docx", ".txt"}


def test_sqlalchemy_url_escapes_special_password_characters() -> None:
    """Constructed PostgreSQL URL should safely escape special characters."""
    settings = Settings(
        _env_file=None,
        postgres_user="docqa_user",
        postgres_password="p@ss:word/123?",
        postgres_host="db.internal",
        postgres_port=5433,
        postgres_db="docqa_prod",
        database_url=None,
    )

    url = settings.sqlalchemy_database_url
    assert url.startswith("postgresql+psycopg2://docqa_user:")
    assert "p%40ss%3Aword%2F123%3F@db.internal:5433/docqa_prod" in url


def test_explicit_database_url_overrides_components() -> None:
    """Explicit database_url takes precedence over individual POSTGRES_* fields."""
    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg2://custom:secret@localhost:5432/customdb",
    )
    assert settings.sqlalchemy_database_url == "postgresql+psycopg2://custom:secret@localhost:5432/customdb"

    blank_override = Settings(_env_file=None, database_url="   ")
    assert blank_override.database_url is None


def test_chunk_overlap_must_be_less_than_chunk_size() -> None:
    """Reject invalid chunking configuration where overlap >= chunk size."""
    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        Settings(_env_file=None, chunk_size_tokens=500, chunk_overlap_tokens=500)


def test_small_positive_chunk_settings_allowed_and_invalid_bounds_rejected() -> None:
    """Allow small positive chunk sizes for deterministic tests while enforcing bounds."""
    small = Settings(_env_file=None, chunk_size_tokens=12, chunk_overlap_tokens=3)
    assert small.chunk_size_tokens == 12
    assert small.chunk_overlap_tokens == 3

    minimal = Settings(_env_file=None, chunk_size_tokens=1, chunk_overlap_tokens=0)
    assert minimal.chunk_size_tokens == 1
    assert minimal.chunk_overlap_tokens == 0

    with pytest.raises(ValidationError, match="chunk_size_tokens"):
        Settings(_env_file=None, chunk_size_tokens=0, chunk_overlap_tokens=0)

    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        Settings(_env_file=None, chunk_size_tokens=12, chunk_overlap_tokens=-1)

    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        Settings(_env_file=None, chunk_size_tokens=12, chunk_overlap_tokens=12)


def test_invalid_log_level_and_api_prefix_rejected() -> None:
    """Reject unsupported log levels and malformed API prefixes."""
    with pytest.raises(ValidationError, match="log_level"):
        Settings(_env_file=None, log_level="VERBOSE")

    with pytest.raises(ValidationError, match="api_v1_prefix"):
        Settings(_env_file=None, api_v1_prefix="api/v1")


def test_cors_and_extension_parsing_and_storage_path(tmp_path: Path) -> None:
    """Normalize comma-separated lists and resolve storage path."""
    settings = Settings(
        _env_file=None,
        cors_origins=" http://localhost:5173 , http://localhost:3000 ",
        allowed_extensions="PDF, .docx, txt ",
        storage_dir=str(tmp_path / "docs"),
        max_upload_size_mb=10,
    )

    assert settings.cors_origin_list == ["http://localhost:5173", "http://localhost:3000"]
    assert settings.allowed_extension_set == {".pdf", ".docx", ".txt"}
    assert settings.storage_path == (tmp_path / "docs").resolve()
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024


def test_chunking_strategy_defaults_and_recursive_bounds_validation() -> None:
    """Verify default chunking strategy and reject invalid recursive character bounds."""
    defaults = Settings(_env_file=None)
    assert defaults.chunking_strategy == "token"
    assert defaults.recursive_chunk_size_chars == 1000
    assert defaults.recursive_chunk_overlap_chars == 150

    rec = Settings(
        _env_file=None,
        chunking_strategy="recursive_character",
        recursive_chunk_size_chars=500,
        recursive_chunk_overlap_chars=100,
    )
    assert rec.chunking_strategy == "recursive_character"

    with pytest.raises(ValidationError, match="chunking_strategy"):
        Settings(_env_file=None, chunking_strategy="unsupported")

    with pytest.raises(ValidationError, match="recursive_chunk_overlap_chars"):
        Settings(
            _env_file=None,
            recursive_chunk_size_chars=200,
            recursive_chunk_overlap_chars=200,
        )

    with pytest.raises(ValidationError, match="recursive_chunk_size_chars"):
        Settings(
            _env_file=None,
            recursive_chunk_size_chars=0,
            recursive_chunk_overlap_chars=0,
        )
