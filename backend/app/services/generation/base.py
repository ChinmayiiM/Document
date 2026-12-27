"""Abstract interface for local LLM answer-generation providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(slots=True)
class LLMGenerationRequest:
    """Structured prompt and generation parameters passed to an LLM provider."""

    system_prompt: str
    user_prompt: str
    temperature: float = 0.1
    max_tokens: int = 768
    expect_json: bool = True


@dataclass(slots=True)
class LLMGenerationResponse:
    """Normalized output returned by a local LLM provider."""

    raw_text: str
    provider_name: str
    model_name: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None


class BaseLLMProvider(ABC):
    """Provider abstraction so local generation backends can be swapped cleanly."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        """Generate a completion from the configured local model."""

    def close(self) -> None:
        """Release any underlying network or client resources."""
        return None
