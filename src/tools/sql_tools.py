from langchain_core.tools import StructuredTool
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from src.database.models.chunk import Chunk
from src.database.models.document import Document
from src.tools.schemas import (
    CountReviewsInput,
    HospitalStatisticsInput,
    ListHospitalsInput,
    PhysicianStatisticsInput,
    SearchReviewsInput,
)


class SQLTools:
    """Controlled read-only queries for review data."""

    def __init__(self, session: Session) -> None:
        self.session = session

    @staticmethod
    def _hospital():
        return Document.document_metadata["hospital_name"].as_string()

    @staticmethod
    def _physician():
        return Document.document_metadata["physician_name"].as_string()

    def count_reviews(
        self,
        hospital_name: str | None = None,
    ) -> dict:
        statement = select(func.count(Document.id))

        if hospital_name:
            statement = statement.where(
                func.lower(self._hospital()) == hospital_name.lower()
            )

        return {
            "total_reviews": self.session.scalar(statement) or 0,
            "hospital_name": hospital_name,
        }

    def list_hospitals(self, limit: int = 100) -> dict:
        hospital = self._hospital()

        statement = (
            select(hospital)
            .where(hospital.is_not(None), func.trim(hospital) != "")
            .distinct()
            .order_by(hospital)
            .limit(limit)
        )

        hospitals = list(self.session.scalars(statement).all())

        return {
            "hospitals": hospitals,
            "total_hospitals": len(hospitals),
        }

    def get_hospital_statistics(self, limit: int = 100) -> dict:
        hospital = self._hospital()
        count = func.count(Document.id)

        statement = (
            select(
                hospital.label("hospital_name"),
                count.label("review_count"),
            )
            .where(hospital.is_not(None), func.trim(hospital) != "")
            .group_by(hospital)
            .order_by(count.desc(), hospital.asc())
            .limit(limit)
        )

        rows = self.session.execute(statement).mappings().all()

        return {
            "statistics": [dict(row) for row in rows],
            "total_returned": len(rows),
        }

    def get_physician_statistics(
        self,
        hospital_name: str | None = None,
        limit: int = 100,
    ) -> dict:
        physician = self._physician()
        hospital = self._hospital()
        count = func.count(Document.id)

        statement = (
            select(
                physician.label("physician_name"),
                hospital.label("hospital_name"),
                count.label("review_count"),
            )
            .where(
                physician.is_not(None),
                func.trim(physician) != "",
                hospital.is_not(None),
                func.trim(hospital) != "",
            )
        )

        if hospital_name:
            statement = statement.where(
                func.lower(hospital) == hospital_name.lower()
            )

        statement = (
            statement
            .group_by(physician, hospital)
            .order_by(
                count.desc(),
                physician.asc(),
                hospital.asc(),
            )
            .limit(limit)
        )

        rows = self.session.execute(statement).mappings().all()

        return {
            "statistics": [dict(row) for row in rows],
            "total_returned": len(rows),
        }

    def search_reviews(
        self,
        text_query: str | None = None,
        hospital_name: str | None = None,
        physician_name: str | None = None,
        limit: int = 10,
    ) -> dict:
        hospital = self._hospital()
        physician = self._physician()

        statement = (
            select(
                Chunk.id.label("chunk_id"),
                Document.title.label("review_title"),
                Chunk.content.label("review_text"),
                Document.document_metadata["review_id"].as_string().label(
                    "review_id"
                ),
                Document.document_metadata["visit_id"].as_string().label(
                    "visit_id"
                ),
                hospital.label("hospital_name"),
                physician.label("physician_name"),
            )
            .join(Document, Chunk.document_id == Document.id)
        )

        if text_query:
            pattern = (
                text_query.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            statement = statement.where(
                Chunk.content.ilike(f"%{pattern}%", escape="\\")
            )

        if hospital_name:
            statement = statement.where(
                func.lower(hospital) == hospital_name.lower()
            )

        if physician_name:
            statement = statement.where(
                func.lower(physician) == physician_name.lower()
            )

        statement = (
            statement
            .order_by(
                Document.title,
                Chunk.chunk_index,
                Chunk.id,
            )
            .limit(limit)
        )

        rows = self.session.execute(statement).mappings().all()

        return {
            "results": [
                {
                    **dict(row),
                    "chunk_id": str(row["chunk_id"]),
                }
                for row in rows
            ],
            "total_returned": len(rows),
        }


def build_sql_tools(session: Session) -> list[StructuredTool]:
    """Create LangChain tools using the caller-managed session."""
    sql = SQLTools(session)

    return [
        StructuredTool.from_function(
            func=sql.count_reviews,
            name="count_reviews",
            description="Count reviews, optionally filtered by hospital.",
            args_schema=CountReviewsInput,
        ),
        StructuredTool.from_function(
            func=sql.list_hospitals,
            name="list_hospitals",
            description="List distinct hospital names.",
            args_schema=ListHospitalsInput,
        ),
        StructuredTool.from_function(
            func=sql.get_hospital_statistics,
            name="get_hospital_statistics",
            description="Count reviews per hospital, highest count first.",
            args_schema=HospitalStatisticsInput,
        ),
        StructuredTool.from_function(
            func=sql.get_physician_statistics,
            name="get_physician_statistics",
            description=(
                "Count reviews per physician and hospital, "
                "optionally filtered by hospital."
            ),
            args_schema=PhysicianStatisticsInput,
        ),
        StructuredTool.from_function(
            func=sql.search_reviews,
            name="search_reviews",
            description=(
                "Search review text by literal substring and/or exact "
                "hospital or physician filters. Use RAG for semantic search."
            ),
            args_schema=SearchReviewsInput,
        ),
    ]
