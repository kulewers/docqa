import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ConfigDict, StringConstraints

from docqa.answering.service import (
    AnswerEvent,
    AnswerFinished,
    AnswerSearching,
    AnswerStarted,
    AnswerText,
    Citation,
    ConversationNotFoundError,
)
from docqa.api.dependencies import AnswersDep, ConversationsDep, CurrentUser
from docqa.api.errors import describe_llm_error
from docqa.db.models import Conversation
from docqa.llm.base import LLMError

router = APIRouter(prefix="/conversations", tags=["conversations"])

NOT_FOUND = "Conversation not found"


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str | None
    created_at: datetime


class TurnOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    question: str
    standalone_question: str
    answerable: bool
    answer: str
    citations: list[Citation]
    created_at: datetime


class ConversationWithTurns(ConversationOut):
    turns: list[TurnOut]


class QuestionRequest(BaseModel):
    # PostgreSQL cannot store the character \0.
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=1000, pattern=r"^[^\x00]*$"
        ),
    ]


@router.post("", status_code=201)
async def create_conversation(
    user: CurrentUser, conversations: ConversationsDep
) -> ConversationOut:
    conversation = Conversation(id=uuid.uuid4(), owner_id=user.id)
    await conversations.add(conversation)
    return ConversationOut.model_validate(conversation)


@router.get("")
async def list_conversations(
    user: CurrentUser, conversations: ConversationsDep
) -> list[ConversationOut]:
    return [ConversationOut.model_validate(c) for c in await conversations.list_all(user.id)]


@router.get("/{conversation_id}")
async def get_conversation(
    conversation_id: uuid.UUID, user: CurrentUser, conversations: ConversationsDep
) -> ConversationWithTurns:
    conversation = await conversations.get(conversation_id, user.id)
    if conversation is None:
        raise HTTPException(404, NOT_FOUND)
    turns = await conversations.list_turns(conversation_id, user.id)
    return ConversationWithTurns(
        **ConversationOut.model_validate(conversation).model_dump(),
        turns=[TurnOut.model_validate(turn) for turn in turns],
    )


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: uuid.UUID, user: CurrentUser, conversations: ConversationsDep
) -> None:
    if not await conversations.delete(conversation_id, user.id):
        raise HTTPException(404, NOT_FOUND)


@dataclass(frozen=True)
class RunningAnswer:
    first: AnswerEvent
    rest: AsyncGenerator[AnswerEvent]


async def start_answer(
    conversation_id: uuid.UUID,
    body: QuestionRequest,
    user: CurrentUser,
    answers: AnswersDep,
    request: Request,
) -> AsyncIterator[RunningAnswer]:
    """Wait for the first event before the response starts.

    Until then a failure can still become a normal HTTP error. Being a dependency, this also closes
    the answer when the client disconnects, which stops the model.
    """
    async with aclosing(answers.ask(user.id, conversation_id, body.question)) as events:
        try:
            first = await _unless_disconnected(request, anext(events))
        except ConversationNotFoundError:
            raise HTTPException(404, NOT_FOUND) from None
        yield RunningAnswer(first, events)


async def _unless_disconnected[T](request: Request, work: Awaitable[T]) -> T:
    """Stop the work when the client leaves. FastAPI only notices that once a response is sent."""
    task = asyncio.ensure_future(work)
    gone = asyncio.create_task(_disconnected(request))
    try:
        await asyncio.wait([task, gone], return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            raise HTTPException(499, "The client closed the connection")
        return task.result()
    finally:
        # Wait until both have really stopped, because the caller closes the generator next.
        task.cancel()
        gone.cancel()
        await asyncio.wait([task, gone])


async def _disconnected(request: Request) -> None:
    # `request.is_disconnected()` does not work here: behind a middleware it always returns False.
    while (await request.receive())["type"] != "http.disconnect":
        pass


@router.post(
    "/{conversation_id}/questions",
    response_class=EventSourceResponse,
    responses={
        404: {"description": NOT_FOUND},
        502: {"description": "The language model gave an unusable reply"},
        503: {"description": "The language model is unavailable"},
        504: {"description": "The language model took too long"},
    },
)
async def ask_question(
    answer: Annotated[RunningAnswer, Depends(start_answer)],
) -> AsyncIterator[ServerSentEvent]:
    """Answer from the user's documents, as server-sent events.

    - `searching`: the next `queries`, when the model searches again. Often there are none.
    - `start`: `standalone_question`, `answerable` and `citations`. These are final.
    - `text`: the next piece of the answer, in `text`.
    - `done`: the stored turn. Without this event the answer is incomplete and was not stored.
    - `error`: the answer broke off, with the reason in `detail`.
    """
    yield _to_sse(answer.first)
    try:
        async for event in answer.rest:
            yield _to_sse(event)
    except LLMError as exc:
        _, detail = describe_llm_error(exc)
        yield ServerSentEvent(event="error", data={"detail": detail})
    except ConversationNotFoundError:
        yield ServerSentEvent(event="error", data={"detail": NOT_FOUND})


def _to_sse(event: AnswerEvent) -> ServerSentEvent:
    match event:
        case AnswerSearching():
            return ServerSentEvent(event="searching", data=event)
        case AnswerStarted():
            return ServerSentEvent(event="start", data=event)
        case AnswerText():
            return ServerSentEvent(event="text", data=event)
        case AnswerFinished():
            return ServerSentEvent(event="done", data=TurnOut.model_validate(event.turn))
