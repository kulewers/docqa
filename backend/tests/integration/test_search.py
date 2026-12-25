import uuid

import pytest

from docqa.db.database import Database
from docqa.db.models import Document, User
from docqa.db.repositories import PostgresDocumentRepository, PostgresUserRepository
from docqa.embeddings.base import DIMENSIONS, Vector
from docqa.ingestion.passages import Passage
from docqa.retrieval.search import PostgresChunkSearch

pytestmark = pytest.mark.integration


def vector(*start: float) -> Vector:
    return [*start, *[0.0] * (DIMENSIONS - len(start))]


async def add_document(
    database: Database, owner: User, chunks: dict[str, Vector], model: str = "test-model"
) -> Document:
    documents = PostgresDocumentRepository(database)
    document = Document(
        id=uuid.uuid4(),
        owner_id=owner.id,
        filename="manual.pdf",
        media_type="application/pdf",
        sha256=uuid.uuid4().hex,
    )
    await documents.add(document)
    passages = [Passage(text, page_number=1) for text in chunks]
    await documents.finish(document.id, passages, list(chunks.values()), model)
    return document


async def add_user(database: Database, name: str) -> User:
    user = User(email=f"{name}@example.com", password_hash="hash")
    await PostgresUserRepository(database).add(user)
    return user


async def test_closest_chunks_come_first(database: Database) -> None:
    anna = await add_user(database, "anna")
    document = await add_document(
        database,
        anna,
        {"far": vector(0, 1), "same": vector(1), "near": vector(0.8, 0.6), "opposite": vector(-1)},
    )
    hits = await PostgresChunkSearch(database).by_vector(anna.id, vector(1), "test-model", 3)
    assert [hit.content for hit in hits] == ["same", "near", "far"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.8, 0.0], abs=1e-6)
    assert (hits[0].document_id, hits[0].filename, hits[0].page_number) == (
        document.id,
        "manual.pdf",
        1,
    )


async def test_search_never_returns_someone_elses_chunks(database: Database) -> None:
    anna, bob = await add_user(database, "anna"), await add_user(database, "bob")
    await add_document(database, anna, {"anna's secret": vector(1)})
    await add_document(database, bob, {"bob's note": vector(0, 1)})
    hits = await PostgresChunkSearch(database).by_vector(bob.id, vector(1), "test-model", 10)
    assert [hit.content for hit in hits] == ["bob's note"]


async def test_vectors_of_another_model_are_skipped_until_reindexed(database: Database) -> None:
    documents, search = PostgresDocumentRepository(database), PostgresChunkSearch(database)
    anna = await add_user(database, "anna")
    old = await add_document(database, anna, {"old": vector(1)}, model="old-model")
    await add_document(database, anna, {"new": vector(1)}, model="new-model")

    hits = await search.by_vector(anna.id, vector(1), "new-model", 10)
    assert [hit.content for hit in hits] == ["new"]

    assert await documents.reset_outdated("new-model") == [old.id]
    # Running it again finds the same document, in case the first run was interrupted.
    assert await documents.reset_outdated("new-model") == [old.id]
    assert await documents.begin_processing(old.id) is not None
    await documents.finish(old.id, [Passage("old")], [vector(1)], "new-model")
    assert await documents.reset_outdated("new-model") == []
    assert len(await search.by_vector(anna.id, vector(1), "new-model", 10)) == 2
