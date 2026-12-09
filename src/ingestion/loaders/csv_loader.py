import csv
from pathlib import Path
from src.ingestion.schemas import SourceDocument


class CSVDocumentLoader:
    """Load structured review records from a CSV file."""

    REQUIRED_COLUMNS = {
        "review_id",
        "visit_id",
        "review",
        "physician_name",
        "hospital_name",
    }

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)

    def load(self) -> list[SourceDocument]:
        """Load and validate CSV records as source documents."""

        documents: list[SourceDocument] = []
        seen_review_ids: set[str] = set()

        with self.file_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("CSV file is empty or has no header")

            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError("CSV contains duplicate column names")

            missing_columns = (
                self.REQUIRED_COLUMNS - set(reader.fieldnames)
            )

            if missing_columns:
                raise ValueError(
                    f"CSV is missing required columns: "
                    f"{sorted(missing_columns)}"
                )

            for row in reader:
                row_number = reader.line_num

                if None in row:
                    raise ValueError(
                        f"Unexpected extra fields at CSV line {row_number}"
                    )

                values = {
                    column: (row.get(column) or "").strip()
                    for column in self.REQUIRED_COLUMNS
                }

                missing_values = [
                    column
                    for column, value in values.items()
                    if not value
                ]

                if missing_values:
                    raise ValueError(
                        f"Missing required values at CSV line "
                        f"{row_number}: {missing_values}"
                    )

                review_id = values["review_id"]

                if review_id in seen_review_ids:
                    raise ValueError(
                        f"Duplicate review_id '{review_id}' "
                        f"at CSV line {row_number}"
                    )

                seen_review_ids.add(review_id)

                documents.append(
                    SourceDocument(
                        title=f"Review {review_id}",
                        source=(
                            f"{self.file_path.as_posix()}"
                            f"#review_id={review_id}"
                        ),
                        content=values["review"],
                        metadata={
                            "review_id": review_id,
                            "visit_id": values["visit_id"],
                            "physician_name": values["physician_name"],
                            "hospital_name": values["hospital_name"],
                        },
                    )
                )

        return documents
