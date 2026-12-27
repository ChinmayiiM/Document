"""Unit tests for SentenceTransformerEmbeddingProvider and vector validation."""

import math
from typing import Any

import pytest

from app.core.exceptions import EmbeddingDimensionMismatchError, EmbeddingError
from app.services.embedding.sentence_transformer_provider import (
    SentenceTransformerEmbeddingProvider,
)


class _FakeModel:
    """Lightweight mock mimicking SentenceTransformer.encode and dimension getter."""

    def __init__(
        self,
        *,
        dim: int = 384,
        actual_dim: int | None = None,
        return_nan: bool = False,
        fail_on_encode: bool = False,
    ) -> None:
        self.dim = dim
        self.actual_dim = actual_dim if actual_dim is not None else dim
        self.return_nan = return_nan
        self.fail_on_encode = fail_on_encode
        self.encode_calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        self.encode_calls.append(list(texts))
        if self.fail_on_encode:
            raise RuntimeError("inference exploded")
        rows: list[list[float]] = []
        for idx, _text in enumerate(texts):
            if self.return_nan:
                vec = [math.nan] + [0.0] * (self.actual_dim - 1)
            else:
                val = 1.0 / math.sqrt(self.actual_dim) if normalize_embeddings else float(idx + 1)
                vec = [val] * self.actual_dim
            rows.append(vec)
        return rows


@pytest.fixture(autouse=True)
def _clear_embedding_model_cache() -> None:
    SentenceTransformerEmbeddingProvider.clear_cache()


def test_embedding_output_shape_and_batch_processing() -> None:
    """Generates exact (N x 384) finite vectors across configured batches."""
    fake_model = _FakeModel(dim=384)
    provider = SentenceTransformerEmbeddingProvider(
        model_name="mock/all-MiniLM-L6-v2",
        expected_dimension=384,
        batch_size=2,
        normalize_embeddings=True,
        model_loader=lambda _m, _d: fake_model,
    )

    vectors = provider.embed_texts(["a", "b", "c", "d", "e"])

    assert len(vectors) == 5
    assert all(len(v) == 384 for v in vectors)
    assert all(all(math.isfinite(x) for x in v) for v in vectors)
    # 5 items with batch_size=2 -> 3 encode calls ([2, 2, 1])
    assert [len(call) for call in fake_model.encode_calls] == [2, 2, 1]


def test_empty_input_returns_empty_without_loading_model() -> None:
    """Empty input returns [] immediately without invoking the model loader."""
    loader_called = False

    def _loader(_m: str, _d: str) -> Any:
        nonlocal loader_called
        loader_called = True
        return _FakeModel()

    provider = SentenceTransformerEmbeddingProvider(
        model_name="mock/empty-test",
        expected_dimension=384,
        model_loader=_loader,
    )
    assert provider.embed_texts([]) == []
    assert loader_called is False


def test_dimension_mismatch_fails_clearly() -> None:
    """Mismatched declared or actual output dimension raises EmbeddingDimensionMismatchError."""
    # Case 1: Model declares 768 when schema expects 384
    provider_declared = SentenceTransformerEmbeddingProvider(
        model_name="mock/wrong-declared-dim",
        expected_dimension=384,
        model_loader=lambda _m, _d: _FakeModel(dim=768),
    )
    with pytest.raises(EmbeddingDimensionMismatchError, match="768"):
        provider_declared.embed_texts(["hello"])

    # Case 2: Model declares 384 but returns 128-d vectors
    provider_actual = SentenceTransformerEmbeddingProvider(
        model_name="mock/wrong-actual-dim",
        expected_dimension=384,
        model_loader=lambda _m, _d: _FakeModel(dim=384, actual_dim=128),
    )
    with pytest.raises(EmbeddingDimensionMismatchError, match="128"):
        provider_actual.embed_texts(["hello"])


def test_non_finite_vector_rejected() -> None:
    """Vectors containing NaN or Inf values are rejected with EmbeddingError."""
    provider = SentenceTransformerEmbeddingProvider(
        model_name="mock/nan-model",
        expected_dimension=384,
        model_loader=lambda _m, _d: _FakeModel(dim=384, return_nan=True),
    )
    with pytest.raises(EmbeddingError, match="non-finite"):
        provider.embed_texts(["hello"])


def test_model_instance_is_reused_across_calls_and_providers() -> None:
    """Model loader is invoked only once per (model_name, device)."""
    load_count = 0
    shared_fake = _FakeModel(dim=384)

    def _counting_loader(_m: str, _d: str) -> Any:
        nonlocal load_count
        load_count += 1
        return shared_fake

    p1 = SentenceTransformerEmbeddingProvider(
        model_name="mock/reused-model",
        expected_dimension=384,
        model_loader=_counting_loader,
    )
    p2 = SentenceTransformerEmbeddingProvider(
        model_name="mock/reused-model",
        expected_dimension=384,
        model_loader=_counting_loader,
    )

    p1.embed_texts(["first"])
    p1.embed_texts(["second"])
    p2.embed_texts(["third"])

    assert load_count == 1


def test_model_load_and_inference_failures_raise_sanitized_embedding_error() -> None:
    """Loader and inference exceptions are converted into sanitized EmbeddingError."""
    def _broken_loader(_m: str, _d: str) -> Any:
        raise OSError("disk read error")

    p_load_fail = SentenceTransformerEmbeddingProvider(
        model_name="mock/broken-load",
        expected_dimension=384,
        model_loader=_broken_loader,
    )
    with pytest.raises(EmbeddingError, match="Unable to load embedding model"):
        p_load_fail.embed_texts(["hello"])

    p_infer_fail = SentenceTransformerEmbeddingProvider(
        model_name="mock/broken-infer",
        expected_dimension=384,
        model_loader=lambda _m, _d: _FakeModel(dim=384, fail_on_encode=True),
    )
    with pytest.raises(EmbeddingError, match="Failed to generate embeddings"):
        p_infer_fail.embed_texts(["hello"])
