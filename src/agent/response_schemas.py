from dataclasses import dataclass
from typing import Literal
from src.retrieval.context_builder import ContextSource


@dataclass(frozen=True, slots=True)
class AssistantResponse:
    """Unified response returned by the assistant workflow."""

    question: str
    answer: str
    route: Literal["sql", "rag", "hybrid"]
    sources: tuple[ContextSource, ...] = ()
    retrieved_count: int = 0

    @property
    def has_sources(self) -> bool:
        """Whether the response includes supporting RAG sources."""

        return bool(self.sources)