"""Application domain and HTTP exception definitions."""

from typing import Any


class AppException(Exception):
    """Base exception mapped to standardized JSON error responses."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "internal_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class ConfigurationError(AppException):
    """Raised when required application configuration is invalid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=500,
            error_code="configuration_error",
            details=details,
        )


class DatabaseUnavailableError(AppException):
    """Raised when the database or required pgvector extension is unreachable."""

    def __init__(
        self,
        message: str = "Database service is currently unavailable.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="database_unavailable",
            details=details,
        )


class NotFoundError(AppException):
    """Raised when a requested resource does not exist."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=404,
            error_code="not_found",
            details=details,
        )


class ConflictError(AppException):
    """Raised when an operation conflicts with existing resource state."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=409,
            error_code="conflict",
            details=details,
        )


class RequestValidationException(AppException):
    """Raised when domain-level input validation fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=422,
            error_code="validation_error",
            details=details,
        )


class InvalidDocumentError(AppException):
    """Raised when an uploaded document fails content, signature, or filename validation."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=400,
            error_code="invalid_document",
            details=details,
        )


class UnsupportedMediaTypeError(AppException):
    """Raised when an uploaded file has an unsupported extension or MIME type."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=415,
            error_code="unsupported_media_type",
            details=details,
        )


class PayloadTooLargeError(AppException):
    """Raised when an uploaded file exceeds the configured maximum file size."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=413,
            error_code="payload_too_large",
            details=details,
        )


class StorageOperationError(AppException):
    """Raised when a document storage filesystem operation fails safely."""

    def __init__(
        self,
        message: str = "Document storage operation failed.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=500,
            error_code="storage_error",
            details=details,
        )


class ChunkingError(AppException):
    """Raised when document text chunking or tokenization fails."""

    def __init__(
        self,
        message: str = "Document chunking failed.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=500,
            error_code="chunking_error",
            details=details,
        )


class EmbeddingError(AppException):
    """Raised when loading the embedding model or generating embeddings fails."""

    def __init__(
        self,
        message: str = "Embedding generation failed.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=500,
            error_code="embedding_error",
            details=details,
        )


class EmbeddingDimensionMismatchError(EmbeddingError):
    """Raised when model output vector dimensions do not match the configured schema dimension."""

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        AppException.__init__(
            self,
            message,
            status_code=500,
            error_code="embedding_dimension_mismatch",
            details=details,
        )


class IndexingError(AppException):
    """Raised when document indexing (chunking, embedding, or persistence) fails."""

    def __init__(
        self,
        message: str = "Document indexing failed.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=500,
            error_code="indexing_error",
            details=details,
        )


class LLMProviderUnavailableError(AppException):
    """Raised when the configured LLM provider is unreachable or times out."""

    def __init__(
        self,
        message: str = "Language model service is currently unavailable.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="llm_provider_unavailable",
            details=details,
        )


class LLMAuthenticationError(AppException):
    """Raised when LLM provider authentication or API key validation fails."""

    def __init__(
        self,
        message: str = "Language model provider authentication failed.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="llm_authentication_error",
            details=details,
        )


class LLMRateLimitError(AppException):
    """Raised when the LLM provider rejects a request due to rate limit or quota exhaustion."""

    def __init__(
        self,
        message: str = "Language model rate limit or quota exceeded. Please try again later.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=429,
            error_code="llm_rate_limited",
            details=details,
        )


class LLMModelNotFoundError(AppException):
    """Raised when the configured model is not available on the LLM provider."""

    def __init__(
        self,
        message: str = "Configured language model is not available on the provider.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="llm_model_not_found",
            details=details,
        )


class LLMGenerationError(AppException):
    """Raised when the LLM provider returns an invalid, empty, or unexpected response."""

    def __init__(
        self,
        message: str = "Failed to generate a grounded answer from the language model.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=502,
            error_code="llm_generation_error",
            details=details,
        )


class RateLimitExceededError(AppException):
    """Raised when a client exceeds the configured API rate limit."""

    def __init__(
        self,
        message: str = "Rate limit exceeded. Please try again later.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=429,
            error_code="rate_limit_exceeded",
            details=details,
        )


class DemoModeRestrictedError(AppException):
    """Raised when an operation is disabled in public demo mode."""

    def __init__(
        self,
        message: str = "This operation is disabled in public demo mode.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=403,
            error_code="demo_mode_restricted",
            details=details,
        )
