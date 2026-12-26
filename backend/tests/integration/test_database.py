import uuid
from datetime import UTC, datetime, timedelta

import pytest
from alembic import command
from alembic.config import Config
from opentelemetry.trace import StatusCode
from pydantic import SecretStr
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from docqa.config import DatabaseSettings
from docqa.db.database import Database
from docqa.db.models import Chunk, Document, DocumentStatus, LoginSession, User
from docqa.db.repositories import (
    DuplicateError,
    PostgresDocumentRepository,
    PostgresUserRepository,
)
from docqa.embeddings.base import DIMENSIONS
from docqa.ingestion.passages import Passage
from docqa.telemetry import span
from tests.recorder import Recorder

pytestmark = pytest.mark.integration

VECTOR = [1.0] * DIMENSIONS


async def add_user(database: Database, name: str = "anna") -> User:
    user = User(email=f"{name}@example.com", password_hash="hash")
    await PostgresUserRepository(database).add(user)
    return user


def make_document(owner: User, sha256: str = "abc", status: str = "pending") -> Document:
    return Document(
        id=uuid.uuid4(),
        owner_id=owner.id,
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


async def test_users_and_sessions(database: Database) -> None:
    users = PostgresUserRepository(database)
    anna = await add_user(database)
    with pytest.raises(DuplicateError):
        await add_user(database)

    now = datetime.now(UTC)
    old = LoginSession(token_hash="old", user_id=anna.id, expires_at=now + timedelta(days=1))
    await users.add_session(old, now)
    found = await users.get_by_session("old", now)
    assert found is not None
    assert found.email == "anna@example.com"

    later = now + timedelta(days=2)
    assert await users.get_by_session("old", later) is None
    new = LoginSession(token_hash="new", user_id=anna.id, expires_at=later + timedelta(days=1))
    await users.add_session(new, later)
    async with database.transaction() as session:
        assert (await session.scalars(select(LoginSession.token_hash))).all() == ["new"]
    await users.delete_session("new")
    assert await users.get_by_session("new", later) is None


async def test_documents_belong_to_their_owner(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    anna, bob = await add_user(database, "anna"), await add_user(database, "bob")
    first, second = make_document(anna, "a"), make_document(anna, "b")
    await documents.add(first)
    await documents.add(second)
    await documents.begin_processing(first.id)
    await documents.finish(first.id, [Passage("text")], [VECTOR], "test-model")

    assert [d.id for d in await documents.list_all(anna.id)] == [second.id, first.id]
    assert await documents.get(first.id, anna.id) is not None
    assert len(await documents.list_chunks(first.id, anna.id)) == 1

    assert await documents.list_all(bob.id) == []
    assert await documents.get(first.id, bob.id) is None
    assert await documents.get_by_hash("a", bob.id) is None
    assert await documents.list_chunks(first.id, bob.id) == []
    assert await documents.delete(first.id, bob.id) is False


async def test_duplicates_are_per_owner(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    anna, bob = await add_user(database, "anna"), await add_user(database, "bob")
    await documents.add(make_document(anna))
    with pytest.raises(DuplicateError):
        await documents.add(make_document(anna))
    await documents.add(make_document(bob))


async def test_processing_twice_leaves_one_set_of_chunks(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    anna = await add_user(database)
    document = make_document(anna)
    await documents.add(document)

    for attempt in (1, 2):  # As when the first worker dies and the job is delivered again.
        started = await documents.begin_processing(document.id)
        assert started is not None
        assert (started.status, started.attempts) == (DocumentStatus.PROCESSING, attempt)
    for _ in range(2):
        await documents.finish(
            document.id,
            [Passage("one", page_number=1), Passage("two")],
            [VECTOR, VECTOR],
            "test-model",
        )

    chunks = await documents.list_chunks(document.id, anna.id)
    assert [(c.ordinal, c.content, c.page_number) for c in chunks] == [
        (0, "one", 1),
        (1, "two", None),
    ]
    assert await documents.begin_processing(document.id) is None


async def test_finishing_a_deleted_document_does_nothing(database: Database) -> None:
    await PostgresDocumentRepository(database).finish(
        uuid.uuid4(), [Passage("text")], [VECTOR], "test-model"
    )


async def test_delete_also_removes_the_chunks(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    anna = await add_user(database)
    document = make_document(anna)
    await documents.add(document)
    await documents.finish(document.id, [Passage("text")], [VECTOR], "test-model")

    assert await documents.delete(document.id, anna.id) is True
    assert await documents.delete(document.id, anna.id) is False
    async with database.transaction() as session:
        assert await session.scalar(select(func.count()).select_from(Chunk)) == 0


async def test_unknown_status_is_refused(database: Database) -> None:
    anna = await add_user(database)
    with pytest.raises(IntegrityError):
        await PostgresDocumentRepository(database).add(make_document(anna, status="magic"))


async def test_availability(database: Database) -> None:
    assert await database.is_available() is True
    nowhere = Database(
        DatabaseSettings(url=SecretStr("postgresql+asyncpg://docqa:docqa@127.0.0.1:1/docqa"))
    )
    assert await nowhere.is_available() is False
    await nowhere.aclose()


async def test_queries_are_traced_without_their_values(
    database: Database, recorder: Recorder
) -> None:
    async with database.transaction() as session:
        await session.execute(text("SELECT 1"))  # Outside a trace, so it is not recorded.
    with span("request"):
        async with database.transaction() as session:
            await session.execute(text("SELECT CAST(:word AS text)"), {"word": "secret"})
        with pytest.raises(DBAPIError) as failure:
            async with database.transaction() as session:
                await session.execute(text("INSERT INTO nothing VALUES (:a)"), {"a": "secret"})
    assert "secret" not in str(failure.value)

    spans = recorder.spans()
    assert set(spans) == {"request", "db SELECT", "db INSERT"}
    query, failed, request = spans["db SELECT"], spans["db INSERT"], spans["request"]
    assert "secret" not in query.to_json() + failed.to_json()
    assert query.parent is not None and request.context is not None
    assert query.parent.span_id == request.context.span_id
    assert failed.status.status_code is StatusCode.ERROR
