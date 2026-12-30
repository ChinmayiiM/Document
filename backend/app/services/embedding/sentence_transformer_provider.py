"""Sentence Transformers local embedding provider with managed model reuse."""

import logging
import os
import threading
from collections.abc import Callable, Sequence
from typing import Any

from app.core.exceptions import EmbeddingDimensionMismatchError, EmbeddingError
from app.services.embedding.base import BaseEmbeddingProvider, validate_embedding_vectors

logger = logging.getLogger(__name__)

ModelLoader = Callable[[str, str], Any]


def _default_sentence_transformer_loader(model_name: str, device: str) -> Any:
    """Load a SentenceTransformer model on the configured device."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """Local open-source Sentence Transformers embedding provider.

    Uses a thread-safe class-level cache keyed by (model_name, device) so models
    are loaded once and reused across chunks and requests.
    """

    _model_cache: dict[tuple[str, str], Any] = {}
    _cache_lock = threading.Lock()

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension: int = 384,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        device: str = "cpu",
        model_loader: ModelLoader | None = None,
    ) -> None:
        if expected_dimension < 1:
            raise EmbeddingError("expected_dimension must be positive.")
        if batch_size < 1:
            raise EmbeddingError("batch_size must be positive.")

        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self._model_loader = model_loader or _default_sentence_transformer_loader
        self._instance_model: Any | None = None

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached model instances (primarily for test isolation)."""
        with cls._cache_lock:
            cls._model_cache.clear()

    def preload(self) -> dict[str, Any]:
        """Eagerly load and validate the embedding model, returning safe diagnostics."""
        self._get_model()
        return {
            "model_name": self.model_name,
            "expected_dimension": self.expected_dimension,
            "device": self.device,
            "hf_home": os.environ.get("HF_HOME") or "default",
        }

    def _get_model(self) -> Any:
        """Return a managed reusable model instance, validating its output dimension."""
        if self._instance_model is not None:
            return self._instance_model

        cache_key = (self.model_name, self.device)
        with self._cache_lock:
            model = self._model_cache.get(cache_key)
            if model is None:
                try:
                    model = self._model_loader(self.model_name, self.device)
                except EmbeddingError:
                    raise
                except Exception as exc:
                    logger.error(
                        "Failed to load SentenceTransformer model '%s' on device '%s'.",
                        self.model_name,
                        self.device,
                    )
                    raise EmbeddingError(
                        f"Unable to load embedding model '{self.model_name}'."
                    ) from exc

                self._validate_model_declared_dimension(model)
                self._model_cache[cache_key] = model
                logger.info(
                    "Loaded embedding model '%s' (dim=%d, device=%s, normalize=%s).",
                    self.model_name,
                    self.expected_dimension,
                    self.device,
                    self.normalize_embeddings,
                )
            else:
                self._validate_model_declared_dimension(model)

            self._instance_model = model
            return model

    def _validate_model_declared_dimension(self, model: Any) -> None:
        """Validate the model's reported dimension against the configured pgvector dimension."""
        getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        if callable(getter):
            declared_dim = getter()
            if declared_dim is not None and int(declared_dim) != self.expected_dimension:
                raise EmbeddingDimensionMismatchError(
                    f"Configured embedding dimension is {self.expected_dimension}, "
                    f"but model '{self.model_name}' outputs dimension {int(declared_dim)}."
                )

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts in batches and validate every returned vector."""
        if not texts:
            return []

        cleaned_inputs = [str(t) for t in texts]
        model = self._get_model()

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned_inputs), self.batch_size):
            batch = cleaned_inputs[start : start + self.batch_size]
            try:
                raw_output = model.encode(
                    batch,
                    batch_size=self.batch_size,
                    normalize_embeddings=self.normalize_embeddings,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except EmbeddingError:
                raise
            except Exception as exc:
                logger.error(
                    "Embedding inference failed for model '%s' (batch_size=%d).",
                    self.model_name,
                    len(batch),
                )
                raise EmbeddingError(
                    f"Failed to generate embeddings with model '{self.model_name}'."
                ) from exc

            batch_rows = raw_output.tolist() if hasattr(raw_output, "tolist") else list(raw_output)
            validated_batch = validate_embedding_vectors(
                batch_rows,
                expected_count=len(batch),
                expected_dimension=self.expected_dimension,
                model_name=self.model_name,
            )
            all_vectors.extend(validated_batch)

        return all_vectors
