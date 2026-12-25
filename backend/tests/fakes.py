"""In-memory stand-ins for the container's dependencies."""

import uuid
from collections.abc import Sequence

from pydantic import BaseModel

from docqa.container import Container
from docqa.db.models import Document
from docqa.db.repositories import DocumentRepository
from docqa.llm.base import LLMClient, Message


class FakeLLM(LLMClient):
    def __init__(self, *, available: bool = True) -> None:
        self.available = available

    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        raise NotImplementedError

    async def is_available(self) -> bool:
        return self.available

    async def aclose(self) -> None:
        pass


class FakeDatabase:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available

    async def is_available(self) -> bool:
        return self.available


class InMemoryDocumentRepository(DocumentRepository):
    def __init__(self, documents: Sequence[Document] = ()) -> None:
        self._documents = {document.id: document for document in documents}

    async def add(self, document: Document) -> None:
        self._documents[document.id] = document

    async def get(self, document_id: uuid.UUID) -> Document | None:
        return self._documents.get(document_id)

    async def list_all(self) -> Sequence[Document]:
        return sorted(self._documents.values(), key=lambda d: d.created_at, reverse=True)

    async def delete(self, document_id: uuid.UUID) -> bool:
        return self._documents.pop(document_id, None) is not None


def fake_container(
    *, llm_up: bool = True, database_up: bool = True, documents: Sequence[Document] = ()
) -> Container:
    return Container(
        llm=FakeLLM(available=llm_up),
        database=FakeDatabase(available=database_up),
        documents=InMemoryDocumentRepository(documents),
    )
