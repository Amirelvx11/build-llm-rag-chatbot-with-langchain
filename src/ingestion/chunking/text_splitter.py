from dataclasses import dataclass
from src.ingestion.schemas import SourceDocument


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A chunk of a source document."""

    content: str
    chunk_index: int
    metadata: dict[str, str]


class TextSplitter:
    """Split documents into overlapping text chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be greater than zero")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_document(
        self,
        document: SourceDocument,
    ) -> list[DocumentChunk]:
        """Split one document into ordered chunks."""

        text = document.content.strip()

        if not text:
            raise ValueError("Document content cannot be empty")

        chunks: list[DocumentChunk] = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk_content = text[start:end].strip()

            if chunk_content:
                chunks.append(
                    DocumentChunk(
                        content=chunk_content,
                        chunk_index=len(chunks),
                        metadata=document.metadata.copy(),
                    )
                )

            if end >= len(text):
                break

            next_start = end - self.chunk_overlap

            if next_start <= start:
                raise RuntimeError("Text splitter failed to advance")

            start = next_start

        return chunks

    def split_documents(
        self,
        documents: list[SourceDocument],
    ) -> list[DocumentChunk]:
        """Split multiple documents into chunks."""

        return [
            chunk
            for document in documents
            for chunk in self.split_document(document)
        ]
