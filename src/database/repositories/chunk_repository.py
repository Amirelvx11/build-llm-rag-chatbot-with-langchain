import math
import uuid
from collections.abc import Sequence
from sqlalchemy import select, func
from sqlalchemy.orm import Session, selectinload
from src.database.models.chunk import Chunk
from src.database.models.document import Document # Register ORM relationship target.


MAX_RETRIEVAL_LIMIT = 100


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

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        document_id: uuid.UUID | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve chunks ordered by ascending cosine distance."""

        if not 1 <= limit <= MAX_RETRIEVAL_LIMIT:
            raise ValueError(
                f"limit must be between 1 and {MAX_RETRIEVAL_LIMIT}"
            )

        if len(query_embedding) != 768:
            raise ValueError(
                "query_embedding must contain exactly 768 dimensions"
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in query_embedding
        ):
            raise ValueError(
                "query_embedding must contain only finite numeric values"
            )

        vector = [float(value) for value in query_embedding]

        distance = Chunk.embedding.cosine_distance(vector)

        statement = (
            select(Chunk, distance.label("distance"))
            .options(selectinload(Chunk.document))
            .order_by(distance.asc(), Chunk.id.asc())
            .limit(limit)
        )

        if document_id is not None:
            statement = statement.where(
                Chunk.document_id == document_id
            )

        results = self.session.execute(statement).all()

        return [
            (chunk, float(distance))
            for chunk, distance in results
        ]

    def full_text_search(
        self,
        query: str,
        *,
        limit: int = 5,
        document_id: uuid.UUID | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve chunks using PostgreSQL full-text search."""

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            raise ValueError("query cannot be empty")

        if not 1 <= limit <= MAX_RETRIEVAL_LIMIT:
            raise ValueError(
                f"limit must be between 1 and {MAX_RETRIEVAL_LIMIT}"
            )

        search_query = func.websearch_to_tsquery(
            "english",
            query,
        )

        rank = func.ts_rank_cd(
            Chunk.search_vector,
            search_query,
        )

        statement = (
            select(Chunk, rank.label("rank"))
            .where(Chunk.search_vector.op("@@")(search_query))
            .options(selectinload(Chunk.document))
            .order_by(rank.desc(), Chunk.id.asc())
            .limit(limit)
        )

        if document_id is not None:
            statement = statement.where(
                Chunk.document_id == document_id
            )

        results = self.session.execute(statement).all()

        return [
            (chunk, float(score))
            for chunk, score in results
        ]

    def delete(self, chunk: Chunk) -> None:
        self.session.delete(chunk)
        self.session.flush()
