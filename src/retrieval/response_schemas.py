from dataclasses import dataclass
from src.retrieval.context_builder import ContextSource


@dataclass(frozen=True, slots=True)
class RAGResponse:
    """Final answer and source references returned by the RAG service."""

    question: str
    answer: str
    sources: tuple[ContextSource, ...]
    retrieved_count: int

    @property
    def has_sources(self) -> bool:
        """Whether the answer has supporting retrieved sources."""

        return bool(self.sources)
