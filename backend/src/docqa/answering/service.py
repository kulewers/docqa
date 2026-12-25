"""Answers a question from the user's documents, as a stream of events."""

import time
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass

import structlog
from pydantic import BaseModel

from docqa.answering.prompts import (
    Evidence,
    StandaloneQuestion,
    answer_messages,
    rewrite_messages,
)
from docqa.config import AnsweringSettings
from docqa.db.models import Turn
from docqa.db.repositories import ConversationRepository
from docqa.llm.base import LLMClient, LLMResponseError
from docqa.retrieval.retriever import Retriever
from docqa.retrieval.search import SearchHit

log = structlog.get_logger()

NOT_FOUND = "I could not find an answer to this in your documents."


class ConversationNotFoundError(Exception):
    pass


class Citation(BaseModel):
    """A copy of the passage an answer is based on."""

    document_id: uuid.UUID
    filename: str
    page_number: int | None
    heading: str | None
    content: str


@dataclass(frozen=True)
class AnswerStarted:
    """Always the first event. It is final: no later event changes the verdict or the citations."""

    standalone_question: str
    answerable: bool
    citations: list[Citation]


@dataclass(frozen=True)
class AnswerText:
    """The next piece of the answer."""

    text: str


@dataclass(frozen=True)
class AnswerFinished:
    """Always the last event. The turn is stored."""

    turn: Turn


type AnswerEvent = AnswerStarted | AnswerText | AnswerFinished


class AnswerService:
    def __init__(
        self,
        conversations: ConversationRepository,
        retriever: Retriever,
        llm: LLMClient,
        settings: AnsweringSettings,
    ) -> None:
        self._conversations = conversations
        self._retriever = retriever
        self._llm = llm
        self._settings = settings

    async def ask(
        self, owner_id: uuid.UUID, conversation_id: uuid.UUID, question: str
    ) -> AsyncGenerator[AnswerEvent]:
        """Raises ConversationNotFoundError or an LLMError. Nothing is stored in that case."""
        start = time.perf_counter()
        if await self._conversations.get(conversation_id, owner_id) is None:
            raise ConversationNotFoundError
        history = await self._conversations.list_turns(
            conversation_id, owner_id, last=self._settings.history_turns
        )
        standalone = await self._make_standalone(question, history)
        passages = await self._retriever.retrieve(owner_id, standalone, self._settings.passages)

        citations: list[Citation] = []
        answer = ""
        if passages:
            messages = answer_messages(standalone, passages)
            async with aclosing(self._llm.stream(messages, Evidence)) as reply:
                async for part in reply:
                    if isinstance(part, Evidence):
                        citations = self._check(part, passages)
                        if not citations:
                            break  # Closes the stream, so the model stops writing.
                        yield AnswerStarted(standalone, True, citations)
                    else:
                        text = _storable(part)
                        answer += text
                        yield AnswerText(text)
            if citations and not answer.strip():
                raise LLMResponseError("LLM returned an empty answer")
        if not citations:
            # Our own words: whatever the model wrote here is not based on the documents.
            answer = NOT_FOUND
            yield AnswerStarted(standalone, False, [])
            yield AnswerText(answer)

        turn = Turn(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            question=question,
            standalone_question=standalone,
            answerable=bool(citations),
            answer=answer,
            citations=[citation.model_dump(mode="json") for citation in citations],
        )
        if not await self._conversations.add_turn(turn, owner_id):
            raise ConversationNotFoundError  # Deleted while the answer was being written.
        log.info(
            "question_answered",
            answerable=turn.answerable,
            passages=len(passages),
            citations=len(citations),
            duration_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        yield AnswerFinished(turn)

    async def _make_standalone(self, question: str, history: Sequence[Turn]) -> str:
        """ "And how heavy is it?" finds nothing by itself; "How heavy is the X200 pump?" does."""
        if not history:
            return question
        reply = await self._llm.generate(rewrite_messages(question, history), StandaloneQuestion)
        return _storable(reply.question).strip() or question

    @staticmethod
    def _check(evidence: Evidence, passages: Sequence[SearchHit]) -> list[Citation]:
        """Keep citations of passages that were really supplied. None left means no answer."""
        if not evidence.answerable:
            return []
        numbers = list(dict.fromkeys(evidence.citations))
        valid = [number for number in numbers if 1 <= number <= len(passages)]
        if len(valid) < len(numbers) or not valid:
            log.warning("bad_citations", cited=numbers[:20], passages=len(passages))
        return [
            Citation(
                document_id=passage.document_id,
                filename=passage.filename,
                page_number=passage.page_number,
                heading=passage.heading,
                content=passage.content,
            )
            for passage in (passages[number - 1] for number in valid)
        ]


def _storable(text: str) -> str:
    # PostgreSQL cannot store this character in a text column.
    return text.replace("\x00", "")
