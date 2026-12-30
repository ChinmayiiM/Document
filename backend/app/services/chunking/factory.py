"""Factory for selecting and constructing configured chunking strategies."""

from app.core.config import Settings
from app.core.exceptions import ChunkingError
from app.services.chunking.base import BaseChunkingStrategy, ChunkingStrategyName
from app.services.chunking.chunking_service import ChunkingService
from app.services.chunking.recursive_character import RecursiveCharacterChunkingStrategy
from app.services.chunking.tokenizer import TokenizerProtocol


def get_chunking_strategy(
    settings: Settings,
    *,
    strategy: str | None = None,
    tokenizer: TokenizerProtocol | None = None,
) -> BaseChunkingStrategy:
    """Return the configured chunking strategy instance without duplicating pipeline logic."""
    selected = (strategy or settings.chunking_strategy).strip().lower()

    if selected == ChunkingStrategyName.TOKEN.value:
        return ChunkingService.from_settings(settings, tokenizer=tokenizer)

    if selected == ChunkingStrategyName.RECURSIVE_CHARACTER.value:
        return RecursiveCharacterChunkingStrategy.from_settings(settings, tokenizer=tokenizer)

    supported = ", ".join(s.value for s in ChunkingStrategyName)
    raise ChunkingError(
        f"Unsupported chunking strategy '{selected}'. Supported strategies: {supported}."
    )
