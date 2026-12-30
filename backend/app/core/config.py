"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError


def normalize_database_url(raw_url: str) -> str:
    """Normalize supported PostgreSQL URLs to SQLAlchemy's postgresql+psycopg2 driver.

    Preserves credentials, host, port, database, and query parameters verbatim without
    mutating environment variables or exposing secrets in error messages.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("DATABASE_URL cannot be empty.")

    lowered = cleaned.lower()
    if lowered.startswith("postgres://"):
        normalized = "postgresql+psycopg2://" + cleaned[len("postgres://") :]
    elif lowered.startswith("postgresql://"):
        normalized = "postgresql+psycopg2://" + cleaned[len("postgresql://") :]
    elif lowered.startswith("postgresql+psycopg2://"):
        normalized = cleaned
    else:
        scheme = cleaned.split("://", 1)[0] if "://" in cleaned else "<missing-scheme>"
        raise ValueError(
            f"Unsupported DATABASE_URL scheme '{scheme}'. "
            "Expected postgres://, postgresql://, or postgresql+psycopg2://."
        )

    try:
        parsed = make_url(normalized)
    except ArgumentError as exc:
        raise ValueError(
            "Invalid DATABASE_URL format. Verify host, port, database, and query parameters."
        ) from exc

    if not parsed.host or not parsed.database:
        raise ValueError("DATABASE_URL must include both a host and a database name.")

    return normalized


class Settings(BaseSettings):
    """Central configuration for the Document Q&A backend."""

    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Application
    app_name: str = "Document Q&A with Citations"
    app_env: Literal["development", "test", "production"] = "development"
    app_version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Database
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "docqa"
    postgres_user: str = "docqa"
    postgres_password: str = "docqa_dev_password"
    database_url: str | None = None
    db_pool_size: int = Field(default=5, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_echo: bool = False

    # Local Storage & Upload Constraints
    storage_dir: str = "./storage"
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)
    allowed_extensions: str = ".pdf,.docx,.txt"
    upload_stream_chunk_size_bytes: int = Field(default=65536, ge=4096, le=4194304)

    # Extraction Safeguards
    extraction_timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)
    max_extraction_pages: int = Field(default=1000, ge=1, le=10000)
    max_extracted_chars_per_document: int = Field(default=10_000_000, ge=10_000, le=100_000_000)
    max_docx_uncompressed_size_mb: int = Field(default=100, ge=1, le=1024)
    scanned_page_min_chars: int = Field(default=20, ge=0, le=500)

    # Chunking
    chunking_strategy: Literal["token", "recursive_character"] = "token"
    chunk_size_tokens: int = Field(default=800, ge=1, le=8192)
    chunk_overlap_tokens: int = Field(default=120, ge=0, le=4096)
    recursive_chunk_size_chars: int = Field(default=1000, ge=1, le=32000)
    recursive_chunk_overlap_chars: int = Field(default=150, ge=0, le=16000)
    tokenizer_model: str | None = None

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = Field(default=384, ge=1, le=4096)
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_normalize: bool = True
    embedding_device: str = "cpu"

    # Retrieval & Generation
    retrieval_top_k: int = Field(default=5, ge=1, le=100)
    retrieval_max_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_min_score: float = Field(default=0.2, ge=0.0, le=1.0)
    retrieval_max_query_length: int = Field(default=2000, ge=10, le=10000)
    retrieval_max_document_ids: int = Field(default=50, ge=1, le=500)
    retrieval_neighbor_window: int = Field(default=1, ge=0, le=3)
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)
    gemini_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    gemini_max_tokens: int = Field(default=768, ge=32, le=8192)
    answer_max_question_length: int = Field(default=2000, ge=10, le=10000)
    answer_max_context_chars: int = Field(default=12000, ge=500, le=100000)
    answer_max_context_chunks: int = Field(default=8, ge=1, le=50)

    # Conversations
    conversation_history_max_messages: int = Field(default=6, ge=0, le=50)
    conversation_history_max_chars: int = Field(default=4000, ge=0, le=32000)
    conversation_max_title_length: int = Field(default=255, ge=1, le=255)

    # Model Cache & Initialization
    hf_home: str | None = None
    preload_embedding_model: bool = False

    # API Rate Limiting (per-IP in-memory sliding window for single-instance deploys)
    rate_limit_enabled: bool = False
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    rate_limit_answers_per_minute: int = Field(default=20, ge=1, le=1000)
    rate_limit_messages_per_minute: int = Field(default=20, ge=1, le=1000)
    rate_limit_uploads_per_minute: int = Field(default=5, ge=1, le=1000)
    rate_limit_reindex_per_minute: int = Field(default=5, ge=1, le=1000)
    trust_proxy_headers: bool = False
    trusted_proxy_hops: int = Field(default=1, ge=1, le=10)

    # Public Demo Mode Safeguards
    public_demo_mode: bool = False
    demo_allow_uploads: bool = True
    demo_max_upload_size_mb: int = Field(default=10, ge=1, le=500)
    demo_max_extraction_pages: int = Field(default=150, ge=1, le=10000)
    demo_rate_limit_answers_per_minute: int = Field(default=10, ge=1, le=1000)
    demo_rate_limit_messages_per_minute: int = Field(default=10, ge=1, le=1000)
    demo_rate_limit_uploads_per_minute: int = Field(default=3, ge=1, le=1000)
    demo_rate_limit_reindex_per_minute: int = Field(default=2, ge=1, le=1000)

    @field_validator("database_url", "tokenizer_model", "gemini_api_key", "hf_home", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_v1_prefix")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            raise ValueError("api_v1_prefix must start with '/'")
        return cleaned.rstrip("/") or "/"

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        valid_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if normalized not in valid_levels:
            raise ValueError(f"log_level must be one of {sorted(valid_levels)}")
        return normalized

    @field_validator("gemini_model")
    @classmethod
    def _validate_gemini_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("gemini_model cannot be empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_chunking_bounds(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens")
        if self.recursive_chunk_overlap_chars >= self.recursive_chunk_size_chars:
            raise ValueError(
                "recursive_chunk_overlap_chars must be strictly less than "
                "recursive_chunk_size_chars"
            )
        if self.retrieval_top_k > self.retrieval_max_top_k:
            raise ValueError("retrieval_top_k must be less than or equal to retrieval_max_top_k")
        return self

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # Validate format early without mutating env vars or leaking credentials.
        normalize_database_url(value)
        return value

    @property
    def sqlalchemy_database_url(self) -> str:
        """Return normalized database_url or construct a PostgreSQL+psycopg2 URL."""
        if self.database_url:
            return normalize_database_url(self.database_url)
        url = URL.create(
            drivername="postgresql+psycopg2",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )
        return url.render_as_string(hide_password=False)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_extension_set(self) -> set[str]:
        """Return normalized lowercase dot-prefixed allowed file extensions."""
        extensions: set[str] = set()
        for item in self.allowed_extensions.split(","):
            cleaned = item.strip().lower()
            if not cleaned:
                continue
            if not cleaned.startswith("."):
                cleaned = f".{cleaned}"
            extensions.add(cleaned)
        return extensions

    @property
    def storage_path(self) -> Path:
        """Return resolved local storage root path."""
        return Path(self.storage_dir).resolve()

    @property
    def resolved_hf_home_path(self) -> Path | None:
        """Return resolved Hugging Face cache directory when explicitly configured."""
        if not self.hf_home:
            return None
        return Path(self.hf_home).resolve()

    @property
    def effective_max_upload_size_mb(self) -> int:
        """Return effective upload size cap, applying stricter demo limits when active."""
        if self.public_demo_mode:
            return min(self.max_upload_size_mb, self.demo_max_upload_size_mb)
        return self.max_upload_size_mb

    @property
    def max_upload_size_bytes(self) -> int:
        """Return maximum allowed upload size in bytes."""
        return self.effective_max_upload_size_mb * 1024 * 1024

    @property
    def effective_max_extraction_pages(self) -> int:
        """Return effective page cap, applying stricter demo limits when active."""
        if self.public_demo_mode:
            return min(self.max_extraction_pages, self.demo_max_extraction_pages)
        return self.max_extraction_pages

    @property
    def effective_rate_limit_enabled(self) -> bool:
        """Enable rate limiting explicitly or whenever public demo mode is active."""
        return self.rate_limit_enabled or self.public_demo_mode

    @property
    def effective_rate_limit_answers_per_minute(self) -> int:
        """Return effective per-IP answer limit per window."""
        if self.public_demo_mode:
            return min(self.rate_limit_answers_per_minute, self.demo_rate_limit_answers_per_minute)
        return self.rate_limit_answers_per_minute

    @property
    def effective_rate_limit_messages_per_minute(self) -> int:
        """Return effective per-IP conversation message limit per window."""
        if self.public_demo_mode:
            return min(
                self.rate_limit_messages_per_minute,
                self.demo_rate_limit_messages_per_minute,
            )
        return self.rate_limit_messages_per_minute

    @property
    def effective_rate_limit_uploads_per_minute(self) -> int:
        """Return effective per-IP document upload limit per window."""
        if self.public_demo_mode:
            return min(self.rate_limit_uploads_per_minute, self.demo_rate_limit_uploads_per_minute)
        return self.rate_limit_uploads_per_minute

    @property
    def effective_rate_limit_reindex_per_minute(self) -> int:
        """Return effective per-IP document reindex limit per window."""
        if self.public_demo_mode:
            return min(self.rate_limit_reindex_per_minute, self.demo_rate_limit_reindex_per_minute)
        return self.rate_limit_reindex_per_minute

    @property
    def resolved_tokenizer_model(self) -> str:
        """Return explicit tokenizer_model or default to the configured embedding_model."""
        return self.tokenizer_model or self.embedding_model

    @property
    def resolved_gemini_api_key(self) -> str | None:
        """Return stripped Gemini API key string when configured, without exposing it in repr."""
        if self.gemini_api_key is None:
            return None
        secret = self.gemini_api_key.get_secret_value().strip()
        return secret or None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    try:
        return Settings()
    except PermissionError:
        return Settings(_env_file=None)
