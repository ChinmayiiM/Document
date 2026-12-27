"""Real tokenizer wrapper compatible with Sentence Transformers embedding models."""

import logging
import threading
from typing import Any, Protocol, runtime_checkable

from app.core.exceptions import ChunkingError

logger = logging.getLogger(__name__)


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface used by the token-aware chunking service."""

    @property
    def name(self) -> str:
        """Identifier of the tokenizer/model."""
        ...

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs without special model wrapper tokens."""
        ...

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs back into readable text."""
        ...

    def count_tokens(self, text: str) -> int:
        """Return exact token count for `text`."""
        ...


class HuggingFaceTokenizer:
    """Managed HuggingFace AutoTokenizer matching the configured embedding model."""

    _cache: dict[str, Any] = {}
    _lock = threading.Lock()

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._tokenizer: Any | None = None

    @property
    def name(self) -> str:
        """Return the configured tokenizer model identifier."""
        return self._model_name

    def _get_backend(self) -> Any:
        """Lazily load and cache the HuggingFace AutoTokenizer instance."""
        if self._tokenizer is not None:
            return self._tokenizer

        with self._lock:
            cached = self._cache.get(self._model_name)
            if cached is not None:
                self._tokenizer = cached
                return cached

            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self._model_name, use_fast=True)
                # Suppress sequence-length warnings when inspecting arbitrarily long pages
                # prior to splitting them into bounded chunks.
                tokenizer.model_max_length = 1_000_000
                self._cache[self._model_name] = tokenizer
                self._tokenizer = tokenizer
                logger.info("Loaded tokenizer for model '%s'.", self._model_name)
                return tokenizer
            except Exception as exc:
                logger.error("Failed to load tokenizer '%s'.", self._model_name)
                raise ChunkingError(
                    f"Unable to load tokenizer for model '{self._model_name}'."
                ) from exc

    def encode(self, text: str) -> list[int]:
        """Tokenize text into integer token IDs without special [CLS]/[SEP] tokens."""
        if not text:
            return []
        backend = self._get_backend()
        token_ids: list[int] = backend.encode(text, add_special_tokens=False)
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs back into a clean string."""
        if not token_ids:
            return ""
        backend = self._get_backend()
        decoded: str = backend.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        return decoded.strip()

    def count_tokens(self, text: str) -> int:
        """Return exact token count produced by the embedding model's tokenizer."""
        return len(self.encode(text))


_TOKENIZER_REGISTRY: dict[str, HuggingFaceTokenizer] = {}
_REGISTRY_LOCK = threading.Lock()


def get_tokenizer(model_name: str) -> HuggingFaceTokenizer:
    """Return a reusable HuggingFaceTokenizer instance for `model_name`."""
    with _REGISTRY_LOCK:
        instance = _TOKENIZER_REGISTRY.get(model_name)
        if instance is None:
            instance = HuggingFaceTokenizer(model_name)
            _TOKENIZER_REGISTRY[model_name] = instance
        return instance
