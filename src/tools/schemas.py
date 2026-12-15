from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToolInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class CountReviewsInput(ToolInput):
    hospital_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Optional exact hospital name.",
    )


class ListHospitalsInput(ToolInput):
    limit: int = Field(default=100, ge=1, le=100)


class HospitalStatisticsInput(ToolInput):
    limit: int = Field(default=100, ge=1, le=100)


class PhysicianStatisticsInput(ToolInput):
    hospital_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Optional exact hospital name.",
    )
    limit: int = Field(default=100, ge=1, le=100)


class SearchReviewsInput(ToolInput):
    text_query: str | None = Field(
        default=None,
        min_length=1,
        max_length=500,
        description="Literal substring to search in review text.",
    )
    hospital_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )
    physician_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )
    limit: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def require_criteria(self):
        if not any(
            (self.text_query, self.hospital_name, self.physician_name)
        ):
            raise ValueError("At least one search criterion is required.")

        return self
