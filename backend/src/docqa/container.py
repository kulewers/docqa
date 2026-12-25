"""The composition root: the one place where concrete classes are chosen and connected."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

from docqa.config import DatabaseSettings, Settings
from docqa.db.database import Database
from docqa.db.repositories import DocumentRepository, PostgresDocumentRepository
from docqa.llm.base import LLMClient
from docqa.llm.providers import create_llm


class HealthProbe(Protocol):
    async def is_available(self) -> bool: ...


@dataclass(frozen=True)
class Container:
    llm: LLMClient
    database: HealthProbe
    documents: DocumentRepository


@asynccontextmanager
async def open_container(
    settings: Settings, database_settings: DatabaseSettings
) -> AsyncIterator[Container]:
    llm = create_llm(settings.llm)
    database = Database(database_settings)
    try:
        yield Container(llm=llm, database=database, documents=PostgresDocumentRepository(database))
    finally:
        await llm.aclose()
        await database.aclose()
