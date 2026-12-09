import uuid
from collections.abc import Sequence
from sqlalchemy import select
from sqlalchemy.orm import Session
from src.database.models.chunk import Chunk


class ChunkRepository:
    """Database operations for document chunks."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        *,
        document_id: uuid.UUID,
        chunk_index: int,
        content: str,
        embedding: list[float],
        token_count: int | None = None,
        metadata: dict | None = None,
    ) -> Chunk:
        chunk = Chunk(
            document_id=document_id,
            chunk_index=chunk_index,
            content=content,
            embedding=embedding,
            token_count=token_count,
            chunk_metadata=metadata or {},
        )

        self.session.add(chunk)
        self.session.flush()

        return chunk

    def create_many(
        self,
        chunks: Sequence[dict],
    ) -> list[Chunk]:
        objects = [Chunk(**chunk) for chunk in chunks]

        self.session.add_all(objects)
        self.session.flush()

        return objects

    def get_by_id(self, chunk_id: uuid.UUID) -> Chunk | None:
        return self.session.get(Chunk, chunk_id)

    def list_by_document(
        self,
        document_id: uuid.UUID,
    ) -> Sequence[Chunk]:
        statement = (
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index)
        )

        return self.session.scalars(statement).all()

    def delete(self, chunk: Chunk) -> None:
        self.session.delete(chunk)
        self.session.flush()
