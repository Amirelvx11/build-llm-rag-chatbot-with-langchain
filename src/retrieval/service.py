from uuid import UUID
from sqlalchemy.orm import Session
from src.core.config import get_settings
from src.database.repositories.chunk_repository import (
    ChunkRepository,
    MAX_RETRIEVAL_LIMIT,
)
from src.llm.embeddings import EmbeddingService
from src.retrieval.ranking import reciprocal_rank_fusion
from src.retrieval.schemas import RetrievalResult


class RetrievalService:
    """Coordinate query embedding, retrieval, and hybrid ranking."""

    def __init__(
        self,
        session: Session,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.settings = get_settings()

        self.chunk_repository = ChunkRepository(session)

        self.embedding_service = embedding_service or EmbeddingService(
            model_name=self.settings.ollama_embedding_model,
            base_url=self.settings.ollama_base_url,
            batch_size=self.settings.embedding_batch_size,
        )

    def retrieve(
        self,
        query: str,
        *,
        limit: int | None = None,
        document_id: UUID | None = None,
        hospital_name: str | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve relevant chunks using hybrid search."""

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            raise ValueError("query cannot be empty")

        result_limit = (
            limit
            if limit is not None
            else self.settings.retrieval_result_limit
        )

        if not 1 <= result_limit <= MAX_RETRIEVAL_LIMIT:
            raise ValueError(
                f"limit must be between 1 and {MAX_RETRIEVAL_LIMIT}"
            )

        if hospital_name is not None:
            if not isinstance(hospital_name, str):
                raise TypeError("hospital_name must be a string")

            hospital_name = hospital_name.strip()

            if not hospital_name:
                raise ValueError("hospital_name cannot be empty")

            if len(hospital_name) > 200:
                raise ValueError("hospital_name cannot exceed 200 characters")

        candidate_limit = max(
            self.settings.retrieval_candidate_limit,
            result_limit,
        )

        query_embedding = self.embedding_service.embed_query(query)

        vector_results = self.chunk_repository.similarity_search(
            query_embedding,
            limit=candidate_limit,
            document_id=document_id,
            hospital_name=hospital_name,
        )

        keyword_results = self.chunk_repository.full_text_search(
            query,
            limit=candidate_limit,
            document_id=document_id,
            hospital_name=hospital_name,
        )

        return reciprocal_rank_fusion(
            vector_results,
            keyword_results,
            limit=result_limit,
            k=self.settings.retrieval_rrf_k,
            vector_weight=self.settings.retrieval_vector_weight,
            keyword_weight=self.settings.retrieval_keyword_weight,
        )
