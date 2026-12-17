import re
from uuid import UUID
from sqlalchemy.orm import Session
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from src.core.logging import get_logger
from src.llm.chat_model import LLMService
from src.llm.prompts import RAG_PROMPT_TEMPLATE
from src.retrieval.context_builder import ContextBuilder
from src.retrieval.response_schemas import RAGResponse
from src.retrieval.service import RetrievalService

logger = get_logger(__name__)

INSUFFICIENT_CONTEXT_ANSWER = (
    "I don't have enough information in the available documents "
    "to answer this question reliably."
)

class RAGResponseValidationError(RuntimeError):
    """Raised when the generated answer fails source citation validation."""

class RAGService:
    """Coordinate hybrid retrieval, context construction, and LLM generation."""

    def __init__(
        self,
        session: Session | None = None,
        *,
        retrieval_service: RetrievalService | None = None,
        context_builder: ContextBuilder | None = None,
        llm_service: LLMService | None = None,
    ) -> None:

        if retrieval_service is not None:
            self.retrieval_service = retrieval_service
        else:
            if session is None:
                raise ValueError(
                    "A database session is required when no retrieval service "
                    "is provided."
                )
            self.retrieval_service = RetrievalService(session)

        self.context_builder = (
            context_builder if context_builder is not None else ContextBuilder()
        )
        self.llm_service = (
            llm_service if llm_service is not None else LLMService()
        )
        self.output_parser = StrOutputParser()

    @staticmethod
    def _has_valid_citations(
        answer: str,
        sources: tuple,
    ) -> bool:
        """Validate bullet formatting and source references."""

        if answer.strip() == INSUFFICIENT_CONTEXT_ANSWER:
            return True

        allowed_citations = {
            f"[{source.source_label}]"
            for source in sources
        }

        lines = [
            line.strip()
            for line in answer.splitlines()
            if line.strip()
        ]

        if not lines:
            return False

        for line in lines:
            if not line.startswith(("- ", "* ")):
                return False

            citations = set(
                re.findall(r"\[Source \d+\]", line)
            )

            if not citations or not citations.issubset(allowed_citations):
                return False

            if not re.search(r"(?:\s*\[Source \d+\])+[.!?]?$", line):
                return False

        return True

    def answer(
        self,
        question: str,
        *,
        limit: int | None = None,
        document_id: UUID | None = None,
        hospital_name: str | None = None,
    ) -> RAGResponse:
        """Answer a question using retrieved documents and local generation."""

        if not isinstance(question, str):
            raise TypeError("question must be a string")

        question = question.strip()

        if not question:
            raise ValueError("question cannot be empty")

        retrieval_results = self.retrieval_service.retrieve(
            question,
            limit=limit,
            document_id=document_id,
            hospital_name=hospital_name,
        )

        context_result = self.context_builder.build(retrieval_results)

        if not context_result.sources:
            logger.info(
                "No usable context found for the submitted question."
            )

            return RAGResponse(
                question=question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                sources=(),
                retrieved_count=len(retrieval_results),
            )

        prompt_value = RAG_PROMPT_TEMPLATE.invoke(
            {
                "question": question,
                "context": context_result.context,
            }
        )

        ai_message = self.llm_service.invoke(prompt_value)

        if ai_message.response_metadata.get("done_reason") == "length":
            raise RuntimeError(
                "The RAG response was truncated by the output token limit."
            )

        answer_text = self.output_parser.invoke(ai_message).strip()

        if not answer_text:
            raise RuntimeError("The LLM returned an empty response.")

        if not self._has_valid_citations(
            answer_text,
            context_result.sources,
        ):
            logger.warning(
                "RAG answer failed citation validation. Retrying once."
            )

            valid_sources = ", ".join(
                f"[{source.source_label}]"
                for source in context_result.sources
            )

            retry_messages = prompt_value.to_messages()
            retry_messages.append(
                HumanMessage(
                    content=(
                        "Your previous answer did not satisfy the citation "
                        "requirements. Rewrite the answer using only the "
                        "retrieved context.\n"
                        "Return separate factual bullet points. Every bullet "
                        "must end with citations from this allowed list: "
                        f"{valid_sources}.\n"
                        "Do not invent citations. Do not include headings, "
                        "uncited sentences, or introductory conclusions.\n"
                        "Never report the number of retrieved sources or "
                        "chunks as the total number of reviews or records.\n"
                        "Return only the corrected answer."
                    )
                )
            )

            ai_message = self.llm_service.invoke(retry_messages)

            if ai_message.response_metadata.get("done_reason") == "length":
                raise RuntimeError(
                    "The retried RAG response was truncated by the "
                    "output token limit."
                )

            answer_text = self.output_parser.invoke(ai_message).strip()

            if not self._has_valid_citations(
                answer_text,
                context_result.sources,
            ):
                raise RAGResponseValidationError(
                    "The LLM failed citation validation after one retry."
                )

        logger.info(
            "RAG answer generated successfully using %d source(s).",
            len(context_result.sources),
        )

        return RAGResponse(
            question=question,
            answer=answer_text,
            sources=context_result.sources,
            retrieved_count=len(retrieval_results),
        )
