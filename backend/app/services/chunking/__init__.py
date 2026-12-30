"""Document chunking package supporting token-aware and recursive character strategies."""

from app.services.chunking.base import (
    BaseChunkingStrategy,
    ChunkingStrategyName,
    ChunkSourceUnit,
    GeneratedChunk,
)
from app.services.chunking.chunking_service import ChunkingService
from app.services.chunking.factory import get_chunking_strategy
from app.services.chunking.recursive_character import RecursiveCharacterChunkingStrategy
from app.services.chunking.tokenizer import (
    HuggingFaceTokenizer,
    TokenizerProtocol,
    get_tokenizer,
)

__all__ = [
    "BaseChunkingStrategy",
    "ChunkSourceUnit",
    "ChunkingService",
    "ChunkingStrategyName",
    "GeneratedChunk",
    "HuggingFaceTokenizer",
    "RecursiveCharacterChunkingStrategy",
    "TokenizerProtocol",
    "get_chunking_strategy",
    "get_tokenizer",
]
