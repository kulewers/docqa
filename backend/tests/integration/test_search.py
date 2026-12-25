import uuid

import pytest
from sqlalchemy import text

from docqa.db.database import Database
from docqa.db.models import Document, User
from docqa.db.repositories import PostgresDocumentRepository, PostgresUserRepository
from docqa.embeddings.base import DIMENSIONS, Vector
from docqa.ingestion.passages import Passage
from docqa.retrieval.search import BY_KEYWORDS, PostgresChunkSearch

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


async def test_keywords_find_exact_codes_and_word_forms(database: Database) -> None:
    search = PostgresChunkSearch(database)
    anna = await add_user(database, "anna")
    texts = ["E-42 means a blocked filter.", "E-43 means a hot motor.", "It weighs 14 kg."]
    await add_document(database, anna, dict.fromkeys(texts, vector(1)))

    async def find(query: str) -> list[str]:
        return [hit.content for hit in await search.by_keywords(anna.id, query, 10)]

    assert (await find("What does E-43 mean?"))[0] == texts[1]
    assert await find("filters") == [texts[0]]
    assert await find("weigh") == [texts[2]]
    # Nothing in common, or only words that are in every text.
    for query in ("zebra", "it is the", "", "'; DROP TABLE chunks; --"):
        assert await find(query) == []
    [hit] = await search.by_keywords(anna.id, "weigh", 10)
    assert (hit.filename, hit.page_number, hit.score > 0) == ("manual.pdf", 1, True)


async def test_keywords_search_the_heading_too(database: Database) -> None:
    documents = PostgresDocumentRepository(database)
    anna = await add_user(database, "anna")
    document = await add_document(database, anna, {})
    passages = [Passage("24 months.", heading="Warranty"), Passage("Warranty is void.")]
    await documents.finish(document.id, passages, [vector(1)] * 2, "test-model")
    hits = await PostgresChunkSearch(database).by_keywords(anna.id, "warranty", 10)
    assert {hit.content for hit in hits} == {"24 months.", "Warranty is void."}


@pytest.mark.parametrize("turned_off", ["enable_sort", "enable_indexscan"])
async def test_keywords_never_miss_or_leak_because_of_other_users(
    database: Database, turned_off: str
) -> None:
    anna, bob = await add_user(database, "anna"), await add_user(database, "bob")
    # Bob has many better matches, which come first in an index that all users share.
    better = {f"pump pump pump {number}": vector(1) for number in range(300)}
    await add_document(database, bob, better)
    only = "A long text that mentions a pump only once."
    await add_document(database, anna, {only: vector(1)})

    values = {"query": "pump", "owner_id": anna.id, "limit": 5}
    async with database.transaction() as session:
        # PostgreSQL chooses by size: read the index in order, or score every row of the owner.
        # Both have to give the same answer.
        await session.execute(text(f"SET LOCAL {turned_off} = off"))
        plan = "\n".join(await session.scalars(text(f"EXPLAIN {BY_KEYWORDS.text}"), values))
        assert ("using ix_chunks_bm25" in plan) == (turned_off == "enable_sort")
        rows = (await session.execute(BY_KEYWORDS, values)).mappings().all()
    assert [row["content"] for row in rows] == [only]
