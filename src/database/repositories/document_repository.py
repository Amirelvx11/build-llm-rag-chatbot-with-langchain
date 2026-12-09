
import uuid
from collections.abc import Sequence
from sqlalchemy import select
from sqlalchemy.orm import Session
from src.database.models.document import Document


class DocumentRepository:
    """Database operations for documents."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        *,
        title: str,
        source: str,
        content_hash: str,
        metadata: dict | None = None,
    ) -> Document:
        document = Document(
            title=title,
            source=source,
            content_hash=content_hash,
            document_metadata=metadata or {},
        )

        self.session.add(document)
        self.session.flush()

        return document

    def create_many(
        self,
        documents: Sequence[dict],
    ) -> list[Document]:
        objects = [Document(**document) for document in documents]

        self.session.add_all(objects)
        self.session.flush()

        return objects

    def get_by_id(self, document_id: uuid.UUID) -> Document | None:
        return self.session.get(Document, document_id)

    def get_by_hash(self, content_hash: str) -> Document | None:
        statement = select(Document).where(
            Document.content_hash == content_hash
        )
        return self.session.scalar(statement)

    def get_existing_hashes(
        self,
        content_hashes: Sequence[str],
    ) -> set[str]:
        if not content_hashes:
            return set()

        statement = select(Document.content_hash).where(
            Document.content_hash.in_(content_hashes)
        )

        return set(self.session.scalars(statement).all())

    def list_all(self) -> Sequence[Document]:
        statement = select(Document).order_by(Document.created_at.desc())
        return self.session.scalars(statement).all()

    def delete(self, document: Document) -> None:
        self.session.delete(document)
        self.session.flush()
