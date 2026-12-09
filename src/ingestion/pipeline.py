import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from src.core.config import get_settings
from src.database.repositories.chunk_repository import ChunkRepository
from src.database.repositories.document_repository import DocumentRepository
from src.database.session import get_session_factory
from src.ingestion.chunking.text_splitter import TextSplitter
from src.ingestion.loaders.csv_loader import CSVDocumentLoader
from src.ingestion.schemas import SourceDocument
from src.llm.embeddings import EmbeddingService


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary of a document ingestion run."""

    total_documents: int
    ingested_documents: int
    skipped_documents: int
    total_chunks: int


class IngestionPipeline:
    """Load, process, embed, and persist source documents."""

    def __init__(
        self,
        file_path: str | Path,
        embedding_service: EmbeddingService | None = None,
        splitter: TextSplitter | None = None,
    ) -> None:
        self.loader = CSVDocumentLoader(file_path)
        self.splitter = splitter or TextSplitter()

        if embedding_service is None:
            settings = get_settings()
            embedding_service = EmbeddingService(
                model_name=settings.ollama_embedding_model,
                base_url=settings.ollama_base_url,
                batch_size=settings.embedding_batch_size,
            )

        self.embedding_service = embedding_service

    @staticmethod
    def _content_hash(document: SourceDocument) -> str:
        """Generate a deterministic hash for a source record."""

        identity = {
            "title": document.title,
            "source": document.source,
            "content": document.content,
            "document_metadata": document.metadata,
        }

        serialized = json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def ingest(self) -> IngestionResult:
        """Ingest new documents and skip previously stored records."""

        documents = self.loader.load()

        if not documents:
            return IngestionResult(0, 0, 0, 0)

        document_hashes = [
            self._content_hash(document)
            for document in documents
        ]

        # Check existing records before performing expensive embeddings.
        with get_session_factory()() as session:
            repository = DocumentRepository(session)
            existing_hashes = repository.get_existing_hashes(
                document_hashes
            )

        new_documents = [
            document
            for document, content_hash in zip(
                documents,
                document_hashes,
                strict=True,
            )
            if content_hash not in existing_hashes
        ]

        if not new_documents:
            return IngestionResult(
                total_documents=len(documents),
                ingested_documents=0,
                skipped_documents=len(documents),
                total_chunks=0,
            )

        new_hashes = [
            self._content_hash(document)
            for document in new_documents
        ]

        document_chunks = [
            self.splitter.split_document(document)
            for document in new_documents
        ]

        flat_chunks = [
            chunk
            for chunks in document_chunks
            for chunk in chunks
        ]

        embeddings = self.embedding_service.embed_documents(
            [chunk.content for chunk in flat_chunks]
        )

        if len(embeddings) != len(flat_chunks):
            raise RuntimeError(
                "Embedding count does not match chunk count"
            )

        document_records = [
            {
                "title": document.title,
                "source": document.source,
                "content_hash": content_hash,
                "document_metadata": document.metadata,
            }
            for document, content_hash in zip(
                new_documents,
                new_hashes,
                strict=True,
            )
        ]

        chunk_records = []
        embedding_index = 0

        # Persist all documents and chunks in one transaction.
        with get_session_factory()() as session:
            with session.begin():
                document_repository = DocumentRepository(session)
                chunk_repository = ChunkRepository(session)

                saved_documents = document_repository.create_many(
                    document_records
                )

                for saved_document, chunks in zip(
                    saved_documents,
                    document_chunks,
                    strict=True,
                ):
                    for chunk in chunks:
                        chunk_records.append(
                            {
                                "document_id": saved_document.id,
                                "chunk_index": chunk.chunk_index,
                                "content": chunk.content,
                                "embedding": embeddings[embedding_index],
                                "token_count": None,
                                "chunk_metadata": chunk.metadata,
                            }
                        )
                        embedding_index += 1

                chunk_repository.create_many(chunk_records)

        return IngestionResult(
            total_documents=len(documents),
            ingested_documents=len(new_documents),
            skipped_documents=len(documents) - len(new_documents),
            total_chunks=len(flat_chunks),
        )
