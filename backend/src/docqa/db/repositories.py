"""Storage of documents. Callers depend on the abstract class; only this file knows SQL."""

import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence

from sqlalchemy import delete, select

from docqa.db.database import Database
from docqa.db.models import Document


class DocumentRepository(ABC):
    @abstractmethod
    async def add(self, document: Document) -> None: ...

    @abstractmethod
    async def get(self, document_id: uuid.UUID) -> Document | None: ...

    @abstractmethod
    async def list_all(self) -> Sequence[Document]:
        """Newest first."""

    @abstractmethod
    async def delete(self, document_id: uuid.UUID) -> bool:
        """Delete the document and its chunks. Returns False if it did not exist."""


class PostgresDocumentRepository(DocumentRepository):
    def __init__(self, database: Database) -> None:
        self._database = database

    async def add(self, document: Document) -> None:
        async with self._database.transaction() as session:
            session.add(document)

    async def get(self, document_id: uuid.UUID) -> Document | None:
        async with self._database.transaction() as session:
            return await session.get(Document, document_id)

    async def list_all(self) -> Sequence[Document]:
        async with self._database.transaction() as session:
            result = await session.scalars(
                select(Document).order_by(Document.created_at.desc(), Document.id)
            )
            return result.all()

    async def delete(self, document_id: uuid.UUID) -> bool:
        async with self._database.transaction() as session:
            deleted = await session.scalar(
                delete(Document).where(Document.id == document_id).returning(Document.id)
            )
            return deleted is not None
