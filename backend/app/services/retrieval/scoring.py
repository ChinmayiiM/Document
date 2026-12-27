"""Cosine distance and similarity conversion utilities for pgvector retrieval.

pgvector's cosine distance operator (`<=>`) returns:
    cosine_distance = 1.0 - cosine_similarity   (range: [0.0, 2.0])

We present scores to API callers as cosine similarity:
    cosine_similarity = 1.0 - cosine_distance   (range: [-1.0, 1.0])

For L2-normalized vectors in positive semantic space, higher similarity means
closer semantic alignment (1.0 = identical direction, 0.0 = orthogonal).
"""

import math


def cosine_distance_to_similarity(distance: float) -> float:
    """Convert pgvector cosine distance [0, 2] to clamped cosine similarity [-1, 1]."""
    if not math.isfinite(distance):
        raise ValueError("Cosine distance must be a finite numeric value.")
    similarity = 1.0 - float(distance)
    clamped = max(-1.0, min(1.0, similarity))
    return round(clamped, 6)


def similarity_to_max_cosine_distance(min_similarity: float) -> float:
    """Convert a minimum cosine similarity threshold [-1, 1] to max pgvector cosine distance."""
    if not math.isfinite(min_similarity) or min_similarity < -1.0 or min_similarity > 1.0:
        raise ValueError("min_similarity must be a finite float between -1.0 and 1.0.")
    return 1.0 - float(min_similarity)
