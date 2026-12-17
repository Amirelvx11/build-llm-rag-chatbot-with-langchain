from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from src.agent.schemas import QueryRoute
from src.core.config import get_settings


class QueryRoutingError(RuntimeError):
    """Raised when the query cannot be classified reliably."""



ROUTER_SYSTEM_PROMPT = """
You are a query router for a medical-review RAG application.

Your task is to classify the user's question and select the required
execution operation. Never answer the user's question.

ROUTE SELECTION

1. sql:
   Use for questions requiring only structured database information:
   - Total review counts.
   - Hospital or physician statistics.
   - Hospital lists.
   - Rankings.
   - Exact metadata filters.
   - Literal text searches.

2. rag:
   Use for semantic questions about review content:
   - Patient complaints and experiences.
   - Common problems and recurring themes.
   - Sentiment and feedback summaries.
   - Meaning and interpretation of reviews.

3. hybrid:
   Use only when BOTH structured database information and semantic
   review analysis are required.

SQL TOOL SELECTION

Available tools and their arguments:

1. count_reviews:
   Arguments: {"hospital_name": string | null}
   Use for total review counts, optionally filtered by hospital.

2. list_hospitals:
   Arguments: {"limit": integer}
   Use when the user requests a list of hospitals.

3. get_hospital_statistics:
   Arguments: {"limit": integer}
   Use for hospital rankings and review-count statistics.

4. get_physician_statistics:
   Arguments: {"hospital_name": string | null, "limit": integer}
   Use for physician review statistics, optionally filtered by hospital.

5. search_reviews:
   Arguments:
   {
       "text_query": string | null,
       "hospital_name": string | null,
       "physician_name": string | null,
       "limit": integer
   }
   Use for searching review records using literal text or metadata.

ROUTING RULES

- For sql and hybrid routes, select the appropriate SQL tool.
- For rag routes, sql_tool and sql_arguments must be null.
- Never select a SQL tool for a purely semantic question.
- Never invent tool arguments or database results.
- Use only explicitly provided hospital and physician names.
- Preserve exact entity names from the user's question.
- Use default limit 100 for hospital and physician statistics.
- Use default limit 10 for review searches.
- Use null for optional filters that are not specified.
- For hybrid questions, select the SQL tool needed for the structured
  part of the question.
- Do not use retrieved document counts as database totals.

HOSPITAL EXTRACTION

Extract hospital_name independently of route classification.

Examples:
- "What problems are reported at Wallace-Hamilton?"
  hospital_name = "Wallace-Hamilton"

- "Summarize feedback at Taylor and Sons."
  hospital_name = "Taylor and Sons"

- "How many reviews are stored?"
  hospital_name = null

EXAMPLES

Question: How many reviews are stored?
route = sql
sql_tool = count_reviews
sql_arguments = {"hospital_name": null}

Question: How many reviews does Wallace-Hamilton have?
route = sql
hospital_name = "Wallace-Hamilton"
sql_tool = count_reviews
sql_arguments = {"hospital_name": "Wallace-Hamilton"}

Question: Which hospital has the most reviews?
route = sql
sql_tool = get_hospital_statistics
sql_arguments = {"limit": 100}

Question: List all hospitals.
route = sql
sql_tool = list_hospitals
sql_arguments = {"limit": 100}

Question: What problems do patients commonly report?
route = rag
sql_tool = null
sql_arguments = null

Question: What problems do patients report at Wallace-Hamilton?
route = rag
hospital_name = "Wallace-Hamilton"
sql_tool = null
sql_arguments = null

Question: What are the most common problems at Wallace-Hamilton,
and how many reviews does that hospital have?
route = hybrid
hospital_name = "Wallace-Hamilton"
sql_tool = count_reviews
sql_arguments = {"hospital_name": "Wallace-Hamilton"}

Return only the structured output matching the QueryRoute schema.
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
