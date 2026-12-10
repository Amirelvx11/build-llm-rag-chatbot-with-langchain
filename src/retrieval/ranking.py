import math
import uuid
from collections.abc import Sequence
from src.database.models.chunk import Chunk
from src.retrieval.schemas import RetrievalResult


def reciprocal_rank_fusion(
    vector_results: Sequence[tuple[Chunk, float]],
    keyword_results: Sequence[tuple[Chunk, float]],
    *,
    limit: int = 5,
    k: int = 60,
    vector_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[RetrievalResult]:
    """Combine vector and keyword rankings using weighted RRF."""

    if limit < 1:
        raise ValueError("limit must be greater than zero")

    if k < 1:
        raise ValueError("k must be greater than zero")

    for name, weight in (
        ("vector_weight", vector_weight),
        ("keyword_weight", keyword_weight),
    ):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{name} must be a positive finite number")

    results: dict[uuid.UUID, dict] = {}

    retrieval_lists = (
        (vector_results, vector_weight, "vector"),
        (keyword_results, keyword_weight, "keyword"),
    )

    for candidates, weight, method in retrieval_lists:
        for rank, (chunk, raw_score) in enumerate(candidates, start=1):

            if not math.isfinite(raw_score):
                raise ValueError("retrieval scores must be finite")

            entry = results.setdefault(
                chunk.id,
                {
                    "chunk": chunk,
                    "score": 0.0,
                    "vector_rank": None,
                    "keyword_rank": None,
                    "vector_distance": None,
                    "keyword_score": None,
                },
            )

            entry["score"] += weight / (k + rank)

            if method == "vector":
                entry["vector_rank"] = rank
                entry["vector_distance"] = float(raw_score)
            else:
                entry["keyword_rank"] = rank
                entry["keyword_score"] = float(raw_score)

    ranked_results = [
        RetrievalResult(**entry)
        for entry in results.values()
    ]

    ranked_results.sort(
        key=lambda result: (
            -result.score,
            str(result.chunk.id),
        )
    )

    return ranked_results[:limit]
