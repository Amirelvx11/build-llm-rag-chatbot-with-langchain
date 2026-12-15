from uuid import UUID
from dataclasses import dataclass
from collections.abc import Mapping
from src.retrieval.schemas import RetrievalResult


ALLOWED_METADATA_FIELDS = frozenset(
    {
        "review_id",
        "visit_id",
        "hospital_name",
        "physician_name",
    }
)

DEFAULT_MAX_CONTEXT_CHARS = 12_000


@dataclass(frozen=True, slots=True)
class ContextSource:
    """Reference to a chunk included in the LLM context."""

    source_label: str
    document_id: UUID
    chunk_id: UUID
    chunk_index: int
    title: str
    source: str
    score: float
    metadata: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ContextResult:
    """Formatted retrieval context and its source references."""

    context: str
    sources: tuple[ContextSource, ...]


class ContextBuilder:
    """Build bounded, traceable context from retrieved chunks."""

    def __init__(
        self,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    ) -> None:
        if (
            isinstance(max_context_chars, bool)
            or not isinstance(max_context_chars, int)
        ):
            raise TypeError("max_context_chars must be an integer")

        if max_context_chars < 1:
            raise ValueError("max_context_chars must be positive")

        self.max_context_chars = max_context_chars

    @staticmethod
    def _safe_metadata(*metadata_dicts: Mapping[str, object],) -> tuple[tuple[str, str], ...]:
        """Extract only explicitly approved metadata fields."""

        metadata = {}

        for metadata_dict in metadata_dicts:
            if not isinstance(metadata_dict, Mapping):
                continue

            for key in ALLOWED_METADATA_FIELDS:
                value = metadata_dict.get(key)

                if value is not None and str(value).strip():
                    metadata[key] = str(value).strip()

        return tuple(sorted(metadata.items()))

    def build(
        self,
        results: list[RetrievalResult],
    ) -> ContextResult:
        """Format ranked retrieval results within the context limit."""

        if not isinstance(results, list):
            raise TypeError("results must be a list")

        context_blocks = []
        sources = []
        current_length = 0

        for result in results:
            chunk = result.chunk
            document = chunk.document

            if document is None:
                raise ValueError(
                    f"Chunk {chunk.id} has no associated document"
                )

            content = chunk.content.strip()

            if not content:
                continue

            metadata = self._safe_metadata(
                document.document_metadata,
                chunk.chunk_metadata,
            )

            source_label = f"Source {len(sources) + 1}"

            metadata_text = "\n".join(
                f"{key}: {value}" for key, value in metadata
            )

            header = (
                f"[{source_label}]\n"
                f"Document: {document.title}\n"
                f"Source: {document.source}\n"
                f"Chunk: {chunk.chunk_index}\n"
            )

            if metadata_text:
                header += f"{metadata_text}\n"

            block = f"{header}\nContent:\n{content}"

            separator = "\n\n" if context_blocks else ""
            required_length = len(separator) + len(block)

            if current_length + required_length > self.max_context_chars:
                break

            context_blocks.append(block)
            current_length += required_length

            sources.append(
                ContextSource(
                    source_label=source_label,
                    document_id=document.id,
                    chunk_id=chunk.id,
                    chunk_index=chunk.chunk_index,
                    title=document.title,
                    source=document.source,
                    score=result.score,
                    metadata=metadata,
                )
            )

        return ContextResult(
            context="\n\n".join(context_blocks),
            sources=tuple(sources),
        )
