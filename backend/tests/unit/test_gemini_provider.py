"""Mocked unit tests for Google GeminiProvider, provider factory, and GEMINI_* settings."""

import logging
import time
import types as pytypes
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import (
    ConfigurationError,
    LLMAuthenticationError,
    LLMGenerationError,
    LLMModelNotFoundError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from app.services.generation.base import LLMGenerationRequest
from app.services.generation.gemini_provider import (
    GeminiProvider,
    _GeminiGroundedAnswerSchema,
)
from app.services.generation.provider_factory import (
    close_all_llm_providers,
    get_llm_provider,
)
from tests.integration.test_real_gemini_smoke import (
    _is_transient_503_unavailable,
    _run_live_gemini_stage,
)


class FakeAPIError(Exception):
    """Minimal stand-in matching google.genai.errors.APIError attributes."""

    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def _make_mock_client(response=None, side_effect=None) -> MagicMock:
    client = MagicMock()
    if side_effect is not None:
        client.models.generate_content.side_effect = side_effect
    else:
        client.models.generate_content.return_value = response
    return client


def test_gemini_settings_defaults_secret_masking_and_validation() -> None:
    """Validates GEMINI_* defaults, SecretStr masking, and empty model rejection."""
    settings = Settings(_env_file=None, gemini_api_key="AIza-super-secret-test-key")
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_timeout_seconds == pytest.approx(60.0)
    assert settings.gemini_temperature == pytest.approx(0.1)
    assert settings.gemini_max_tokens == 768
    assert settings.resolved_gemini_api_key == "AIza-super-secret-test-key"
    # Secret must never leak into Settings repr/str
    assert "AIza-super-secret-test-key" not in repr(settings)
    assert "AIza-super-secret-test-key" not in str(settings)

    blank = Settings(_env_file=None, gemini_api_key="   ")
    assert blank.resolved_gemini_api_key is None

    with pytest.raises(ValidationError, match="gemini_model"):
        Settings(_env_file=None, gemini_model="   ")


def test_gemini_provider_generates_structured_json_and_extracts_usage() -> None:
    """Calls client.models.generate_content with JSON schema and parses token usage."""
    fake_response = pytypes.SimpleNamespace(
        text=(
            '{"answer": "Refund within 30 days [S1].", '
            '"sufficient_evidence": true, "citations": []}'
        ),
        usage_metadata=pytypes.SimpleNamespace(
            prompt_token_count=210,
            candidates_token_count=42,
        ),
    )
    mock_client = _make_mock_client(response=fake_response)
    provider = GeminiProvider(
        api_key="AIza-test-key",
        model_name="gemini-3.5-flash-lite",
        timeout_seconds=30.0,
        client=mock_client,
    )

    resp = provider.generate(
        LLMGenerationRequest(
            system_prompt="Strict grounding prompt",
            user_prompt="Question + context",
            temperature=0.05,
            max_tokens=512,
            expect_json=True,
        )
    )

    assert resp.provider_name == "gemini"
    assert resp.model_name == "gemini-3.5-flash-lite"
    assert resp.prompt_tokens == 210
    assert resp.completion_tokens == 42
    assert resp.latency_ms is not None
    assert '"sufficient_evidence": true' in resp.raw_text

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert call_kwargs["contents"] == "Question + context"
    cfg = call_kwargs["config"]
    if isinstance(cfg, dict):
        assert cfg["system_instruction"] == "Strict grounding prompt"
        assert cfg["temperature"] == 0.05
        assert cfg["max_output_tokens"] == 512
        assert cfg["response_mime_type"] == "application/json"
        assert cfg["response_schema"] is _GeminiGroundedAnswerSchema
    else:
        assert cfg.system_instruction == "Strict grounding prompt"
        assert cfg.temperature == 0.05
        assert cfg.max_output_tokens == 512
        assert cfg.response_mime_type == "application/json"
        assert cfg.response_schema is _GeminiGroundedAnswerSchema


def test_gemini_provider_handles_auth_rate_limit_and_missing_model_safely() -> None:
    """Maps 401/403, 429, and 404 errors cleanly without exposing API keys."""
    secret = "AIza-do-not-leak-me"

    # 401 / 403 -> LLMAuthenticationError (503)
    for code, status in [(401, "UNAUTHENTICATED"), (403, "PERMISSION_DENIED")]:
        provider = GeminiProvider(
            api_key=secret,
            model_name="gemini-3.5-flash-lite",
            client=_make_mock_client(
                side_effect=FakeAPIError(f"API key {secret} invalid", code=code, status=status)
            ),
        )
        with pytest.raises(LLMAuthenticationError) as auth_exc:
            provider.generate(LLMGenerationRequest(system_prompt="s", user_prompt="u"))
        assert auth_exc.value.status_code == 503
        assert secret not in auth_exc.value.message

    # 429 -> LLMRateLimitError (429)
    rate_provider = GeminiProvider(
        api_key=secret,
        model_name="gemini-3.5-flash-lite",
        client=_make_mock_client(
            side_effect=FakeAPIError("Quota exceeded", code=429, status="RESOURCE_EXHAUSTED")
        ),
    )
    with pytest.raises(LLMRateLimitError) as rl_exc:
        rate_provider.generate(LLMGenerationRequest(system_prompt="s", user_prompt="u"))
    assert rl_exc.value.status_code == 429
    assert rl_exc.value.error_code == "llm_rate_limited"

    # 404 -> LLMModelNotFoundError (503)
    not_found_provider = GeminiProvider(
        api_key=secret,
        model_name="gemini-nonexistent",
        client=_make_mock_client(
            side_effect=FakeAPIError("Model not found", code=404, status="NOT_FOUND")
        ),
    )
    with pytest.raises(LLMModelNotFoundError) as nf_exc:
        not_found_provider.generate(LLMGenerationRequest(system_prompt="s", user_prompt="u"))
    assert nf_exc.value.status_code == 503


def test_gemini_provider_handles_timeout_network_unavailable_empty_and_malformed() -> None:
    """Maps timeouts, network errors, 503, empty text, and malformed responses safely."""
    for exc in [
        TimeoutError("timed out"),
        httpx.ReadTimeout("read timeout"),
        httpx.ConnectError("dns failure"),
        ConnectionError("reset by peer"),
        FakeAPIError("backend overloaded", code=503, status="UNAVAILABLE"),
    ]:
        provider = GeminiProvider(
            api_key="AIza-test",
            model_name="gemini-3.5-flash-lite",
            client=_make_mock_client(side_effect=exc),
        )
        with pytest.raises(LLMProviderUnavailableError) as unavail:
            provider.generate(LLMGenerationRequest(system_prompt="s", user_prompt="u"))
        assert unavail.value.status_code == 503

    # Empty response text -> LLMGenerationError (502)
    empty_provider = GeminiProvider(
        api_key="AIza-test",
        model_name="gemini-3.5-flash-lite",
        client=_make_mock_client(response=pytypes.SimpleNamespace(text="   ")),
    )
    with pytest.raises(LLMGenerationError, match="empty"):
        empty_provider.generate(LLMGenerationRequest(system_prompt="s", user_prompt="u"))

    # Malformed response object raising on .text -> LLMGenerationError (502)
    class _BrokenResponse:
        @property
        def text(self) -> str:
            raise ValueError("blocked safety candidate")

    broken_provider = GeminiProvider(
        api_key="AIza-test",
        model_name="gemini-3.5-flash-lite",
        client=_make_mock_client(response=_BrokenResponse()),
    )
    with pytest.raises(LLMGenerationError, match="malformed"):
        broken_provider.generate(LLMGenerationRequest(system_prompt="s", user_prompt="u"))


def test_gemini_provider_validates_configuration_and_factory_requires_api_key() -> None:
    """Rejects missing API key, empty model, and non-positive timeout."""
    with pytest.raises(ConfigurationError, match="API key"):
        GeminiProvider(api_key=None, model_name="gemini-3.5-flash-lite")

    with pytest.raises(ConfigurationError, match="model name"):
        GeminiProvider(api_key="AIza-test", model_name="  ")

    with pytest.raises(ConfigurationError, match="timeout"):
        GeminiProvider(api_key="AIza-test", model_name="gemini-3.5-flash-lite", timeout_seconds=0)

    close_all_llm_providers()
    settings_no_key = Settings(_env_file=None, gemini_api_key=None)
    with pytest.raises(ConfigurationError, match="API key"):
        get_llm_provider(settings_no_key)


def test_gemini_provider_caps_sdk_retries_to_one_attempt_and_single_call_on_503() -> None:
    """Provider configures HttpRetryOptions(attempts=1) and never retries 503 internally."""
    from google import genai

    with patch.object(genai, "Client", return_value=MagicMock()) as mock_client_cls:
        GeminiProvider(
            api_key="AIza-test-key",
            model_name="gemini-3.5-flash-lite",
            timeout_seconds=30.0,
        )
    http_options = mock_client_cls.call_args.kwargs["http_options"]
    assert http_options.retry_options is not None
    assert http_options.retry_options.attempts == 1

    mock_client = _make_mock_client(
        side_effect=FakeAPIError("High demand", code=503, status="UNAVAILABLE")
    )
    provider = GeminiProvider(
        api_key="AIza-test-key",
        model_name="gemini-3.5-flash-lite",
        client=mock_client,
    )
    with pytest.raises(LLMProviderUnavailableError):
        provider.generate(LLMGenerationRequest(system_prompt="s", user_prompt="u"))
    assert mock_client.models.generate_content.call_count == 1


def test_smoke_retry_helper_retries_only_transient_503_up_to_two_attempts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Smoke-test retry helper retries transient 503/UNAVAILABLE once and preserves failures."""
    caplog.set_level(logging.INFO)
    secret = "AIza-secret-should-never-log"

    def _make_503_error() -> LLMProviderUnavailableError:
        try:
            raise FakeAPIError(
                f"High demand key={secret}", code=503, status="UNAVAILABLE"
            )
        except FakeAPIError as cause:
            wrapped = LLMProviderUnavailableError(
                "Language model service is currently unavailable."
            )
            wrapped.__cause__ = cause
            return wrapped

    # 1. Transient 503 followed by success -> succeeds on 2nd attempt and logs retry safely.
    attempts = {"n": 0}

    def _flaky_then_ok() -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _make_503_error()
        return "ok-on-retry"

    with patch("tests.integration.test_real_gemini_smoke.time.sleep") as mock_sleep:
        result = _run_live_gemini_stage(
            _flaky_then_ok,
            stage="grounded_test",
            test_start=time.perf_counter(),
            request_timeout_limit=10.0,
            overall_timeout_seconds=90.0,
            max_attempts=2,
            retry_delay_seconds=1.5,
        )
    assert result == "ok-on-retry"
    assert attempts["n"] == 2
    mock_sleep.assert_called_once_with(1.5)
    assert any(
        "Transient HTTP 503/UNAVAILABLE in grounded_test" in r.message for r in caplog.records
    )
    assert secret not in caplog.text

    # 2. Persistent 503 on both attempts -> caps at 2 attempts and still fails (never passes).
    always_503_calls = {"n": 0}

    def _always_503() -> str:
        always_503_calls["n"] += 1
        raise _make_503_error()

    with (
        patch("tests.integration.test_real_gemini_smoke.time.sleep"),
        pytest.raises(LLMProviderUnavailableError),
    ):
        _run_live_gemini_stage(
            _always_503,
            stage="persistent_503_test",
            test_start=time.perf_counter(),
            request_timeout_limit=10.0,
            overall_timeout_seconds=90.0,
            max_attempts=2,
            retry_delay_seconds=1.5,
        )
    assert always_503_calls["n"] == 2

    # 3. Non-503 failures (auth, rate limit, timeout, 504, malformed JSON, citation failure)
    # must NEVER be retried (1 attempt only).
    non_retryable_errors: list[Exception] = [
        LLMAuthenticationError(),
        LLMRateLimitError(),
        LLMModelNotFoundError(),
        LLMGenerationError("malformed JSON"),
        AssertionError("citation validation failed"),
    ]
    for cause in [
        TimeoutError("timed out"),
        httpx.ReadTimeout("read timeout"),
        httpx.ConnectError("dns fail"),
        FakeAPIError("deadline exceeded", code=504, status="DEADLINE_EXCEEDED"),
    ]:
        err = LLMProviderUnavailableError("unavailable")
        err.__cause__ = cause
        non_retryable_errors.append(err)

    for err in non_retryable_errors:
        assert _is_transient_503_unavailable(err) is False
        calls = {"n": 0}

        def _raise_non_retryable(
            exc: Exception = err,
            counter: dict[str, int] = calls,
        ) -> None:
            counter["n"] += 1
            raise exc

        with (
            patch("tests.integration.test_real_gemini_smoke.time.sleep") as sleep_spy,
            pytest.raises(type(err)),
        ):
            _run_live_gemini_stage(
                _raise_non_retryable,
                stage="non_retryable",
                test_start=time.perf_counter(),
                request_timeout_limit=10.0,
                overall_timeout_seconds=90.0,
            )
        assert calls["n"] == 1
        sleep_spy.assert_not_called()

    # 4. Overall smoke timeout budget prevents retry if insufficient time remains.
    budget_calls = {"n": 0}

    def _raise_503_low_budget() -> None:
        budget_calls["n"] += 1
        raise _make_503_error()

    with (
        patch("tests.integration.test_real_gemini_smoke.time.sleep") as sleep_spy,
        pytest.raises(LLMProviderUnavailableError),
    ):
        _run_live_gemini_stage(
            _raise_503_low_budget,
            stage="low_budget",
            test_start=time.perf_counter() - 88.5,
            request_timeout_limit=10.0,
            overall_timeout_seconds=90.0,
            max_attempts=2,
            retry_delay_seconds=2.0,
        )
    assert budget_calls["n"] == 1
    sleep_spy.assert_not_called()
