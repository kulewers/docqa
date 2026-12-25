import asyncio
import uuid
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError

from docqa.db.database import Database
from docqa.db.models import Conversation, Document, Turn, User
from docqa.db.repositories import (
    PostgresConversationRepository,
    PostgresDocumentRepository,
    PostgresUserRepository,
)
from docqa.embeddings.base import DIMENSIONS
from docqa.ingestion.passages import Passage

pytestmark = pytest.mark.integration

VECTOR = [1.0] * DIMENSIONS


def cite(document_id: uuid.UUID) -> dict[str, Any]:
    return {
        "document_id": str(document_id),
        "filename": "manual.pdf",
        "page_number": 3,
        "heading": "Weight",
        "content": "The pump weighs 14 kg.",
        "quotes": ["14 kg"],
    }


def without_text(citation: dict[str, Any]) -> dict[str, Any]:
    return citation | {"heading": None, "content": None, "quotes": []}


async def add_document(database: Database, owner: User) -> uuid.UUID:
    document = Document(
        id=uuid.uuid4(),
        owner_id=owner.id,
        filename="manual.pdf",
        media_type="application/pdf",
        sha256=uuid.uuid4().hex,
    )
    documents = PostgresDocumentRepository(database)
    await documents.add(document)
    await documents.finish(document.id, [Passage("The pump weighs 14 kg.")], [VECTOR], "m")
    return document.id


async def add_user(database: Database, name: str) -> User:
    user = User(email=f"{name}@example.com", password_hash="hash")
    await PostgresUserRepository(database).add(user)
    return user


async def add_conversation(database: Database, owner: User) -> Conversation:
    conversation = Conversation(id=uuid.uuid4(), owner_id=owner.id)
    await PostgresConversationRepository(database).add(conversation)
    return conversation


def make_turn(conversation: Conversation, question: str, *cited: uuid.UUID) -> Turn:
    return Turn(
        id=uuid.uuid4(),
        conversation_id=conversation.id,
        question=question,
        standalone_question=question,
        answerable=bool(cited),
        answer="14 kg",
        citations=[cite(document_id) for document_id in cited],
    )


async def test_turns_are_numbered_and_the_first_gives_the_title(database: Database) -> None:
    conversations = PostgresConversationRepository(database)
    anna = await add_user(database, "anna")
    conversation = await add_conversation(database, anna)
    assert (conversation.title, conversation.created_at is not None) == (None, True)

    for question in ("a", "b", "c"):
        turn = make_turn(conversation, question)
        assert await conversations.add_turn(turn, anna.id) is True
        assert turn.created_at is not None

    turns = await conversations.list_turns(conversation.id, anna.id)
    assert [(t.ordinal, t.question) for t in turns] == [(0, "a"), (1, "b"), (2, "c")]
    newest = await conversations.list_turns(conversation.id, anna.id, last=2)
    assert [t.question for t in newest] == ["b", "c"]
    stored = await conversations.get(conversation.id, anna.id)
    assert stored is not None
    assert stored.title == "a"


async def test_answers_that_finish_together_get_different_numbers(database: Database) -> None:
    conversations = PostgresConversationRepository(database)
    anna = await add_user(database, "anna")
    conversation = await add_conversation(database, anna)
    turns = [make_turn(conversation, str(number)) for number in range(5)]
    assert all(await asyncio.gather(*(conversations.add_turn(t, anna.id) for t in turns)))
    assert sorted(turn.ordinal for turn in turns) == [0, 1, 2, 3, 4]


async def test_conversations_belong_to_their_owner(database: Database) -> None:
    conversations = PostgresConversationRepository(database)
    anna, bob = await add_user(database, "anna"), await add_user(database, "bob")
    conversation = await add_conversation(database, anna)
    newer = await add_conversation(database, anna)
    await conversations.add_turn(make_turn(conversation, "a"), anna.id)

    assert [c.id for c in await conversations.list_all(anna.id)] == [newer.id, conversation.id]
    assert await conversations.list_all(bob.id) == []
    assert await conversations.get(conversation.id, bob.id) is None
    assert await conversations.list_turns(conversation.id, bob.id) == []
    assert await conversations.add_turn(make_turn(conversation, "b"), bob.id) is False
    assert await conversations.delete(conversation.id, bob.id) is False

    assert await conversations.delete(conversation.id, anna.id) is True
    assert await conversations.add_turn(make_turn(conversation, "c"), anna.id) is False
    async with database.transaction() as session:
        assert await session.scalar(select(func.count()).select_from(Turn)) == 0


@pytest.mark.parametrize("answerable", [True, False])
async def test_answers_and_citations_must_agree(database: Database, answerable: bool) -> None:
    anna = await add_user(database, "anna")
    cited = [await add_document(database, anna)] if answerable else []
    turn = make_turn(await add_conversation(database, anna), "a", *cited)
    turn.answerable = not answerable
    with pytest.raises(IntegrityError, match="ck_turns_citations"):
        await PostgresConversationRepository(database).add_turn(turn, anna.id)


async def test_deleting_a_document_removes_its_text_from_conversations(database: Database) -> None:
    conversations = PostgresConversationRepository(database)
    documents = PostgresDocumentRepository(database)
    anna = await add_user(database, "anna")
    gone, kept = await add_document(database, anna), await add_document(database, anna)
    conversation = await add_conversation(database, anna)
    for cited in ([gone, kept, gone], [kept], []):
        await conversations.add_turn(make_turn(conversation, "a", *cited), anna.id)

    assert await documents.delete(gone, anna.id) is True
    turns = await conversations.list_turns(conversation.id, anna.id)
    removed = without_text(cite(gone))
    assert [t.citations for t in turns] == [[removed, cite(kept), removed], [cite(kept)], []]
    assert [t.answerable for t in turns] == [True, True, False]


async def test_a_document_deleted_while_the_answer_was_written(database: Database) -> None:
    conversations = PostgresConversationRepository(database)
    anna = await add_user(database, "anna")
    document = await add_document(database, anna)
    conversation = await add_conversation(database, anna)
    await PostgresDocumentRepository(database).delete(document, anna.id)
    turn = make_turn(conversation, "a", document)
    await conversations.add_turn(turn, anna.id)
    assert turn.citations == [without_text(cite(document))]


async def test_deleting_and_storing_at_the_same_moment_leaves_no_text(database: Database) -> None:
    conversations = PostgresConversationRepository(database)
    documents = PostgresDocumentRepository(database)
    anna = await add_user(database, "anna")
    conversation = await add_conversation(database, anna)
    for _ in range(20):
        document = await add_document(database, anna)
        await asyncio.gather(
            conversations.add_turn(make_turn(conversation, "a", document), anna.id),
            documents.delete(document, anna.id),
        )
    turns = await conversations.list_turns(conversation.id, anna.id)
    assert len(turns) == 20
    assert all(turn.citations[0]["content"] is None for turn in turns)


async def test_the_migration_removes_text_of_documents_deleted_earlier(
    database: Database, alembic_config: Config
) -> None:
    conversations = PostgresConversationRepository(database)
    anna = await add_user(database, "anna")
    conversation = await add_conversation(database, anna)
    gone, kept = await add_document(database, anna), await add_document(database, anna)
    await conversations.add_turn(make_turn(conversation, "a", gone, kept), anna.id)
    await conversations.add_turn(make_turn(conversation, "b"), anna.id)
    async with database.transaction() as session:
        await session.execute(delete(Document).where(Document.id == gone))

    await asyncio.to_thread(command.downgrade, alembic_config, "0004")
    await asyncio.to_thread(command.upgrade, alembic_config, "head")
    turns = await conversations.list_turns(conversation.id, anna.id)
    assert [t.citations for t in turns] == [[without_text(cite(gone)), cite(kept)], []]
