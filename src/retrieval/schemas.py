from dataclasses import dataclass
from src.database.models.chunk import Chunk


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """A chunk returned by the hybrid retrieval system."""

    chunk: Chunk
    score: float

    vector_rank: int | None
    keyword_rank: int | None

    vector_distance: float | None
    keyword_score: float | None
