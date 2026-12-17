from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SQLToolName = Literal[
    "count_reviews",
    "list_hospitals",
    "get_hospital_statistics",
    "get_physician_statistics",
    "search_reviews",
]


class QueryRoute(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Literal["sql", "rag", "hybrid"] = Field(
        description="The appropriate execution route.",
    )

    reason: str = Field(
        min_length=1,
        max_length=300,
        description="A brief explanation for the selected route.",
    )

    hospital_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description=(
            "The exact hospital name explicitly mentioned in the "
            "user's question, or null when no hospital is specified."
        ),
    )

    sql_tool: SQLToolName | None = Field(
        default=None,
        description=(
            "The SQL tool required for the structured database "
            "operation. Null when the route does not require SQL."
        ),
    )

    sql_arguments: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Arguments for the selected SQL tool, matching its input "
            "schema. Null when the route does not require SQL."
        ),
    )

    @model_validator(mode="after")
    def validate_route_configuration(self) -> "QueryRoute":
        if self.route in {"sql", "hybrid"}:
            if self.sql_tool is None:
                raise ValueError(f"{self.route} routes require sql_tool.")
            if self.sql_arguments is None:
                raise ValueError(f"{self.route} routes require sql_arguments.")

        elif self.route == "rag":
            if self.sql_tool is not None or self.sql_arguments is not None:
                raise ValueError("rag routes must not include SQL tool configuration.")

        return self

    @field_validator("hospital_name", mode="before")
    @classmethod
    def normalize_null_hospital(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().casefold() in {
            "null",
            "none",
            "",
        }:
            return None

        return value

    @field_validator("sql_tool", mode="before")
    @classmethod
    def normalize_null_sql_tool(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().casefold() in {
            "null",
            "none",
            "",
        }:
            return None

        return value

    @field_validator("sql_arguments", mode="before")
    @classmethod
    def normalize_null_sql_arguments(cls, value: object) -> object:
        if value is None:
            return None

        return value
