from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """A normalized source document ready for ingestion."""

    title: str
    source: str
    content: str
    metadata: dict[str, str]
