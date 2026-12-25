import uuid

import pytest
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from docqa.config import DatabaseSettings
from docqa.db.database import Database
from docqa.db.models import Chunk, Document
from docqa.db.repositories import PostgresDocumentRepository

pytestmark = pytest.mark.integration


def make_document(sha256: str = "abc", status: str = "pending") -> Document:
    return Document(
        id=uuid.uuid4(),
        filename="manual.pdf",
        media_type="application/pdf",
        sha256=sha256,
        status=status,
    )


def test_migrations_match_the_models(alembic_config: Config) -> None:
    command.check(alembic_config)


def test_migrations_can_be_undone_and_reapplied(alembic_config: Config) -> None:
    command.downgrade(alembic_config, "base")
    command.upgrade(alembic_config, "head")


async def test_pgvector_computes_cosine_distance(database: Database) -> None:
    async with database.transaction() as session:
        distance = await session.scalar(text("SELECT '[1,0]'::vector <=> '[0,1]'::vector"))
    assert distance == pytest.approx(1.0)


async def test_add_get_and_list(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    first, second = make_document("a"), make_document("b")
    await documents.add(first)
    await documents.add(second)

    loaded = await documents.get(first.id)
    assert loaded is not None
    assert loaded.filename == "manual.pdf"
    assert loaded.created_at.tzinfo is not None
    assert [d.id for d in await documents.list_all()] == [second.id, first.id]


async def test_delete_also_removes_the_chunks(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    document = make_document()
    await documents.add(document)
    async with database.transaction() as session:
        session.add(Chunk(document_id=document.id, ordinal=0, content="A passage"))

    assert await documents.delete(document.id) is True
    assert await documents.delete(document.id) is False
    async with database.transaction() as session:
        assert await session.scalar(select(func.count()).select_from(Chunk)) == 0


async def test_same_file_cannot_be_stored_twice(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    await documents.add(make_document("same"))
    with pytest.raises(IntegrityError):
        await documents.add(make_document("same"))
    assert len(await documents.list_all()) == 1


async def test_unknown_status_is_refused(database: Database) -> None:
    with pytest.raises(IntegrityError):
        await PostgresDocumentRepository(database).add(make_document(status="magic"))


async def test_availability(database: Database) -> None:
    assert await database.is_available() is True
    nowhere = Database(
        DatabaseSettings(url=SecretStr("postgresql+asyncpg://docqa:docqa@127.0.0.1:1/docqa"))
    )
    assert await nowhere.is_available() is False
    await nowhere.aclose()
