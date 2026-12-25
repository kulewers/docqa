import asyncio
import uuid

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from docqa.db.database import Database
from docqa.db.models import Conversation, Turn, User
from docqa.db.repositories import PostgresConversationRepository, PostgresUserRepository

pytestmark = pytest.mark.integration

CITATION = {"filename": "manual.pdf", "page_number": 3, "content": "14 kg"}


async def add_user(database: Database, name: str) -> User:
    user = User(email=f"{name}@example.com", password_hash="hash")
    await PostgresUserRepository(database).add(user)
    return user


async def add_conversation(database: Database, owner: User) -> Conversation:
    conversation = Conversation(id=uuid.uuid4(), owner_id=owner.id)
    await PostgresConversationRepository(database).add(conversation)
    return conversation


def make_turn(conversation: Conversation, question: str, *, answerable: bool = True) -> Turn:
    return Turn(
        id=uuid.uuid4(),
        conversation_id=conversation.id,
        question=question,
        standalone_question=question,
        answerable=answerable,
        answer="14 kg",
        citations=[CITATION] if answerable else [],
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
    assert turns[0].citations == [CITATION]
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
    turn = make_turn(await add_conversation(database, anna), "a", answerable=answerable)
    turn.answerable = not answerable
    with pytest.raises(IntegrityError, match="ck_turns_citations"):
        await PostgresConversationRepository(database).add_turn(turn, anna.id)
