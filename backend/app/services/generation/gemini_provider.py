"""Google Gemini API provider using the official google-genai SDK (models.generate_content)."""

import logging
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.core.exceptions import (
    ConfigurationError,
    LLMAuthenticationError,
    LLMGenerationError,
    LLMModelNotFoundError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from app.services.generation.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
)

logger = logging.getLogger(__name__)

try:
    import httpx2  # type: ignore[import-not-found]

    _TIMEOUT_EXCEPTIONS: tuple[type[BaseException], ...] = (
        TimeoutError,
        httpx.TimeoutException,
        httpx2.TimeoutException,
    )
    _NETWORK_EXCEPTIONS: tuple[type[BaseException], ...] = (
        httpx.RequestError,
        httpx2.RequestError,
        ConnectionError,
        OSError,
    )
except ImportError:
    _TIMEOUT_EXCEPTIONS = (TimeoutError, httpx.TimeoutException)
    _NETWORK_EXCEPTIONS = (httpx.RequestError, ConnectionError, OSError)


class _GeminiCitationSchema(BaseModel):
    """Structured citation schema enforced during Gemini JSON output generation."""

    source_id: str = Field(..., description="Short source identifier such as S1, S2.")
    document_id: str = Field(..., description="Exact document_id UUID from the cited source.")
    chunk_id: str = Field(..., description="Exact chunk_id UUID from the cited source.")
    source_page_number: int | None = Field(
        default=None,
        description="Exact 1-based PDF page number, or null for non-paginated DOCX/TXT sources.",
    )
    source_locator: str | None = Field(
        default=None,
        description="Exact source_locator string from the cited source.",
    )
    excerpt: str | None = Field(
        default=None,
        description="Verbatim substring from the cited source passage.",
    )


class _GeminiGroundedAnswerSchema(BaseModel):
    """Structured response schema matching CitationValidator's expected JSON contract."""

    answer: str
    sufficient_evidence: bool
    insufficient_evidence_reason: str | None = None
    citations: list[_GeminiCitationSchema] = Field(default_factory=list)


def _extract_error_code(exc: Exception) -> int | None:
    """Extract numeric HTTP status code from google-genai APIError or compatible exceptions."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _extract_error_status(exc: Exception) -> str:
    """Extract symbolic status name (e.g. RESOURCE_EXHAUSTED) without exposing raw secrets."""
    status = getattr(exc, "status", None)
    return str(status).upper() if status else ""


class GeminiProvider(BaseLLMProvider):
    """Stateless Google Gemini provider using google-genai client.models.generate_content()."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str,
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        cleaned_model = model_name.strip() if isinstance(model_name, str) else ""
        if not cleaned_model:
            raise ConfigurationError("Configured Gemini model name cannot be empty.")
        if timeout_seconds <= 0:
            raise ConfigurationError("Gemini timeout must be positive.")

        self.model_name = cleaned_model
        self.timeout_seconds = float(timeout_seconds)
        self._owns_client = client is None

        if client is not None:
            self._client = client
            return

        cleaned_key = api_key.strip() if isinstance(api_key, str) else ""
        if not cleaned_key:
            raise ConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the environment."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ConfigurationError(
                "The official 'google-genai' SDK is not installed in this environment."
            ) from exc

        # Official google-genai HttpOptions.timeout expects milliseconds.
        # Explicitly set connect/read/write/pool timeouts and cap retries to 1 attempt
        # so the underlying httpx client never falls back to timeout=None or retry loops.
        timeout_ms = int(self.timeout_seconds * 1000)
        connect_timeout = min(10.0, self.timeout_seconds)
        http_timeout = httpx.Timeout(
            timeout=self.timeout_seconds,
            connect=connect_timeout,
            read=self.timeout_seconds,
            write=connect_timeout,
            pool=connect_timeout,
        )
        retry_options = (
            types.HttpRetryOptions(attempts=1)
            if hasattr(types, "HttpRetryOptions")
            else None
        )
        self._client = genai.Client(
            api_key=cleaned_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                client_args={"timeout": http_timeout},
                retry_options=retry_options,
            ),
        )

    def close(self) -> None:
        """Close the underlying SDK client if owned and closable."""
        if not self._owns_client:
            return
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def _build_generate_config(self, request: LLMGenerationRequest) -> Any:
        """Build GenerateContentConfig (uses google.genai.types when installed, dict fallback)."""
        config_kwargs: dict[str, Any] = {
            "system_instruction": request.system_prompt,
            "temperature": request.temperature,
            "max_output_tokens": request.max_tokens,
        }
        if request.expect_json:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = _GeminiGroundedAnswerSchema

        try:
            from google.genai import types

            return types.GenerateContentConfig(**config_kwargs)
        except ImportError:
            return config_kwargs

    def _classify_and_raise(self, exc: Exception, *, elapsed_ms: float) -> None:
        """Translate SDK, HTTP, and network errors into sanitized AppException subclasses."""
        if isinstance(exc, _TIMEOUT_EXCEPTIONS):
            logger.warning(
                "Gemini request timed out (model=%s, timeout_s=%.1f, error_type=%s).",
                self.model_name,
                self.timeout_seconds,
                type(exc).__name__,
            )
            raise LLMProviderUnavailableError("Language model request timed out.") from exc

        if isinstance(exc, _NETWORK_EXCEPTIONS):
            logger.warning(
                "Gemini network request failed (model=%s, error_type=%s).",
                self.model_name,
                type(exc).__name__,
            )
            raise LLMProviderUnavailableError(
                "Language model service is currently unavailable."
            ) from exc

        code = _extract_error_code(exc)
        status_name = _extract_error_status(exc)

        if code in (401, 403) or status_name in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
            logger.error(
                "Gemini authentication failed (model=%s, code=%s, elapsed_ms=%.1f).",
                self.model_name,
                code,
                elapsed_ms,
            )
            raise LLMAuthenticationError(
                "Language model provider authentication failed."
            ) from exc

        if code == 429 or status_name == "RESOURCE_EXHAUSTED":
            logger.warning(
                "Gemini rate limit or quota exceeded (model=%s, elapsed_ms=%.1f).",
                self.model_name,
                elapsed_ms,
            )
            raise LLMRateLimitError(
                "Language model rate limit or quota exceeded. Please try again later."
            ) from exc

        if code == 404 or status_name == "NOT_FOUND":
            logger.warning(
                "Gemini model not available (model=%s, code=404, elapsed_ms=%.1f).",
                self.model_name,
                elapsed_ms,
            )
            raise LLMModelNotFoundError(
                "Configured language model is not available on the provider."
            ) from exc

        if code in (503, 504) or status_name in ("UNAVAILABLE", "DEADLINE_EXCEEDED"):
            logger.warning(
                "Gemini service temporarily unavailable (model=%s, code=%s, elapsed_ms=%.1f).",
                self.model_name,
                code,
                elapsed_ms,
            )
            raise LLMProviderUnavailableError(
                "Language model service is currently unavailable."
            ) from exc

        logger.error(
            "Gemini generation error (model=%s, code=%s, error_type=%s, elapsed_ms=%.1f).",
            self.model_name,
            code,
            type(exc).__name__,
            elapsed_ms,
        )
        raise LLMGenerationError(
            "Failed to generate a grounded answer from the language model."
        ) from exc

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        """Invoke Gemini models.generate_content() statelessly and return normalized output."""
        config = self._build_generate_config(request)
        started = time.perf_counter()

        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=request.user_prompt,
                config=config,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._classify_and_raise(exc, elapsed_ms=elapsed_ms)
            raise  # pragma: no cover

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        try:
            raw_text = getattr(response, "text", None)
        except Exception as exc:
            logger.error(
                "Gemini response text extraction failed (model=%s, elapsed_ms=%.1f).",
                self.model_name,
                elapsed_ms,
            )
            raise LLMGenerationError(
                "Language model returned a malformed response."
            ) from exc

        if not isinstance(raw_text, str) or not raw_text.strip():
            logger.warning(
                "Gemini returned empty content (model=%s, elapsed_ms=%.1f).",
                self.model_name,
                elapsed_ms,
            )
            raise LLMGenerationError("Language model returned an empty response.")

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage is not None else None
        completion_tokens = (
            getattr(usage, "candidates_token_count", None) if usage is not None else None
        )

        logger.info(
            "Gemini generation completed (model=%s, prompt_tokens=%s, completion_tokens=%s, "
            "elapsed_ms=%.1f).",
            self.model_name,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
        )

        return LLMGenerationResponse(
            raw_text=raw_text.strip(),
            provider_name=self.provider_name,
            model_name=self.model_name,
            prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
            completion_tokens=(
                int(completion_tokens) if isinstance(completion_tokens, int) else None
            ),
            latency_ms=round(elapsed_ms, 2),
        )
