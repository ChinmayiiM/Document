"""Local Ollama HTTP provider with connection pooling and sanitized error handling."""

import logging
import time
from typing import Any

import httpx

from app.core.exceptions import (
    ConfigurationError,
    LLMGenerationError,
    LLMModelNotFoundError,
    LLMProviderUnavailableError,
)
from app.services.generation.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
)

logger = logging.getLogger(__name__)


class OllamaProvider(BaseLLMProvider):
    """Calls a locally running Ollama server via /api/chat without external APIs or keys."""

    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        timeout_seconds: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not (cleaned_url.startswith("http://") or cleaned_url.startswith("https://")):
            raise ConfigurationError("Invalid local LLM base URL configuration.")
        cleaned_model = model_name.strip()
        if not cleaned_model:
            raise ConfigurationError("Configured local LLM model name cannot be empty.")
        if timeout_seconds <= 0:
            raise ConfigurationError("Local LLM timeout must be positive.")

        self.base_url = cleaned_url
        self.model_name = cleaned_model
        self.timeout_seconds = float(timeout_seconds)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout_seconds),
        )

    def close(self) -> None:
        """Close the managed httpx.Client if owned by this provider."""
        if self._owns_client:
            self._client.close()

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        """Invoke Ollama /api/chat and return sanitized normalized output."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.expect_json:
            payload["format"] = "json"

        started = time.perf_counter()
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            logger.warning(
                "Ollama request timed out (model=%s, timeout_s=%.1f).",
                self.model_name,
                self.timeout_seconds,
            )
            raise LLMProviderUnavailableError(
                "Local language model request timed out."
            ) from exc
        except httpx.RequestError as exc:
            logger.warning(
                "Ollama connection failed (model=%s, error_type=%s).",
                self.model_name,
                type(exc).__name__,
            )
            raise LLMProviderUnavailableError(
                "Local language model service is currently unavailable."
            ) from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if response.status_code == 404:
            logger.warning("Ollama model not found (model=%s, status=404).", self.model_name)
            raise LLMModelNotFoundError(
                "Configured language model is not available on the local provider."
            )

        if response.status_code >= 400:
            # Check for model-not-found messages returned with non-404 status codes.
            error_hint = ""
            try:
                err_body = response.json()
                if isinstance(err_body, dict):
                    error_hint = str(err_body.get("error", "")).lower()
            except ValueError:
                error_hint = ""

            if "not found" in error_hint and "model" in error_hint:
                logger.warning(
                    "Ollama reported missing model (model=%s, status=%d).",
                    self.model_name,
                    response.status_code,
                )
                raise LLMModelNotFoundError(
                    "Configured language model is not available on the local provider."
                )

            logger.error(
                "Ollama returned unexpected HTTP status (model=%s, status=%d, elapsed_ms=%.1f).",
                self.model_name,
                response.status_code,
                elapsed_ms,
            )
            raise LLMGenerationError(
                "Local language model returned an unexpected error."
            )

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(
                "Ollama returned non-JSON HTTP response body (model=%s, elapsed_ms=%.1f).",
                self.model_name,
                elapsed_ms,
            )
            raise LLMGenerationError(
                "Local language model returned a malformed response."
            ) from exc

        if not isinstance(data, dict):
            raise LLMGenerationError("Local language model returned a malformed response.")

        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            logger.warning(
                "Ollama returned empty generated content (model=%s, elapsed_ms=%.1f).",
                self.model_name,
                elapsed_ms,
            )
            raise LLMGenerationError(
                "Local language model returned an empty response."
            )

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")

        logger.info(
            "Ollama generation completed (model=%s, prompt_tokens=%s, completion_tokens=%s, "
            "elapsed_ms=%.1f).",
            self.model_name,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
        )

        return LLMGenerationResponse(
            raw_text=content.strip(),
            provider_name=self.provider_name,
            model_name=str(data.get("model") or self.model_name),
            prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
            completion_tokens=(
                int(completion_tokens) if isinstance(completion_tokens, int) else None
            ),
            latency_ms=round(elapsed_ms, 2),
        )
