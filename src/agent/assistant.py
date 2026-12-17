import json
from typing import Any
from sqlalchemy.orm import Session
from src.agent.query_router import QueryRouter
from src.agent.response_schemas import AssistantResponse
from src.agent.tool_executor import ToolExecutor
from src.retrieval.rag_service import RAGService


class AssistantError(RuntimeError):
    """Raised when the assistant cannot produce a valid response."""


class Assistant:
    """Coordinate SQL, RAG, and hybrid question-answering workflows."""

    def __init__(
        self,
        session: Session,
        *,
        query_router: QueryRouter | None = None,
        tool_executor: ToolExecutor | None = None,
        rag_service: RAGService | None = None,
    ) -> None:
        self.session = session
        self.query_router = query_router or QueryRouter()
        self._tool_executor = tool_executor
        self._rag_service = rag_service

    def _get_tool_executor(self) -> ToolExecutor:
        if self._tool_executor is None:
            self._tool_executor = ToolExecutor(self.session)

        return self._tool_executor

    def _get_rag_service(self) -> RAGService:
        if self._rag_service is None:
            self._rag_service = RAGService(session=self.session)

        return self._rag_service

    def answer(self, question: str) -> AssistantResponse:
        """Route a question and execute its corresponding workflow."""

        if not isinstance(question, str):
            raise TypeError("question must be a string.")

        question = question.strip()

        if not question:
            raise ValueError("question cannot be empty.")

        if len(question) > 4000:
            raise ValueError("question cannot exceed 4000 characters.")

        route_result = self.query_router.route(question)
        route = route_result.route
        hospital_name = route_result.hospital_name

        if route == "sql":
            return self._answer_sql(
                question,
                route_result.sql_tool,
                route_result.sql_arguments,
            )

        if route == "rag":
            return self._answer_rag(question, hospital_name)

        if route == "hybrid":
            return self._answer_hybrid(
                question,
                hospital_name,
                route_result.sql_tool,
                route_result.sql_arguments,
            )

        raise AssistantError(f"Unsupported query route: {route}")

    def _answer_sql(
        self,
        question: str,
        sql_tool: str | None,
        sql_arguments: dict[str, Any] | None,
    ) -> AssistantResponse:
        """Execute the SQL operation selected by the query router."""

        if sql_tool is None or sql_arguments is None:
            raise AssistantError("SQL route is missing its tool configuration.")

        result = self._get_tool_executor().execute_tool(
            tool_name=sql_tool,
            arguments=sql_arguments,
        )

        answer = self._format_sql_result(result)

        return AssistantResponse(
            question=question,
            answer=answer,
            route="sql",
        )

    def _answer_rag(
        self,
        question: str,
        hospital_name: str | None,
    ) -> AssistantResponse:
        """Execute semantic retrieval and answer generation."""

        result = self._get_rag_service().answer(
            question,
            hospital_name=hospital_name,
        )

        return AssistantResponse(
            question=question,
            answer=result.answer,
            route="rag",
            sources=result.sources,
            retrieved_count=result.retrieved_count,
        )


    def _answer_hybrid(
        self,
        question: str,
        hospital_name: str | None,
        sql_tool: str | None,
        sql_arguments: dict[str, Any] | None,
    ) -> AssistantResponse:
        """Execute SQL and RAG and combine their results deterministically."""

        if sql_tool is None or sql_arguments is None:
            raise AssistantError("Hybrid route is missing its SQL tool configuration.")

        sql_result = self._get_tool_executor().execute_tool(
            tool_name=sql_tool,
            arguments=sql_arguments,
        )

        sql_answer = self._format_sql_result(sql_result)

        rag_result = self._get_rag_service().answer(
            "What problems do patients report?",
            hospital_name=hospital_name,
        )

        answer = (
            "Structured database results:\n"
            f"{sql_answer}\n\n"
            "Findings from retrieved reviews:\n"
            f"{rag_result.answer}"
        )

        return AssistantResponse(
            question=question,
            answer=answer,
            route="hybrid",
            sources=rag_result.sources,
            retrieved_count=rag_result.retrieved_count,
        )


    @staticmethod
    def _format_sql_result(result: dict[str, Any]) -> str:
        """Convert structured SQL results into readable JSON text."""

        return json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
