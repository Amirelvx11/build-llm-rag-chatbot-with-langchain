from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class QueryRoute(BaseModel):
    """Validated classification of a user query."""

    model_config = ConfigDict(extra="forbid")

    route: Literal["sql", "rag", "hybrid"] = Field(
        description=(
            "sql for structured database questions, "
            "rag for semantic questions, "
            "hybrid when both are required."
        )
    )

    reason: str = Field(
        min_length=1,
        max_length=300,
        description="Short explanation for the routing decision.",
    )
