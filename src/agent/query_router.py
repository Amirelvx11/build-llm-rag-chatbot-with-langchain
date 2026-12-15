from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from src.agent.schemas import QueryRoute
from src.core.config import get_settings


class QueryRoutingError(RuntimeError):
    """Raised when the query cannot be classified reliably."""


ROUTER_SYSTEM_PROMPT = """
You are a query router for a local medical-review RAG application.

Your task is to classify the user's question into exactly one route:

1. sql:
   Use when the question requires structured database information:
   - Counts and totals
   - Hospital or physician lists
   - Ranking and aggregation
   - Exact metadata filtering
   - Finding records using literal text filters

2. rag:
   Use when the question requires semantic understanding of review text:
   - Summarizing patient feedback
   - Identifying recurring problems or themes
   - Understanding sentiment or meaning
   - Explaining what patients describe
   - Answering questions that require contextual retrieval

3. hybrid:
   Use only when answering correctly requires BOTH:
   - Structured database information
   - Semantic retrieval or analysis of review content

Examples:

Question: How many reviews are stored?
Route: sql

Question: Which hospital has the most reviews?
Route: sql

Question: What problems do patients commonly report?
Route: rag

Question: What are the most common problems at Wallace-Hamilton,
and how many reviews does that hospital have?
Route: hybrid

Important rules:
- Do not answer the user's question.
- Do not generate SQL.
- Do not invent database facts.
- Choose hybrid only when both SQL and RAG are genuinely necessary.
- Prefer sql for exact counts, lists, filters, and statistics.
- Prefer rag for meaning-based questions.
- Return only the fields required by the structured output schema.
"""


class QueryRouter:
    """Classify user questions into SQL, RAG, or hybrid workflows."""

    def __init__(
        self,
        model: BaseChatModel | None = None,
    ) -> None:
        if model is None:
            settings = get_settings()

            model = ChatOllama(
                model=settings.ollama_chat_model,
                base_url=settings.ollama_base_url,
                temperature=0,
                reasoning=False,
                client_kwargs={
                    "timeout": settings.ollama_timeout,
                },
            )

        self.model = model.with_structured_output(
            QueryRoute,
            method="json_schema",
        )

    def route(self, question: str) -> QueryRoute:
        """Classify a user question and validate the model's output."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if len(question) > 4000:
            raise ValueError("Question cannot exceed 4000 characters.")

        try:
            result = self.model.invoke(
                [
                    ("system", ROUTER_SYSTEM_PROMPT),
                    ("human", question),
                ]
            )

            if not isinstance(result, QueryRoute):
                result = QueryRoute.model_validate(result)

            return result

        except Exception as exc:
            raise QueryRoutingError(
                "Failed to classify the user question."
            ) from exc
