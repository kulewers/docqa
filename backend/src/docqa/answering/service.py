"""Answers a question from the user's documents, as a stream of events."""

import time
import uuid
from collections.abc import AsyncGenerator, Iterator, Sequence
from contextlib import aclosing, contextmanager
from dataclasses import dataclass, field
from typing import Literal

import structlog
from pydantic import BaseModel

from docqa.answering.prompts import (
    Evidence,
    StandaloneQuestion,
    answer_messages,
    rewrite_messages,
)
from docqa.answering.quotes import contains_quote
from docqa.answering.strategies import SearchStrategy
from docqa.config import AnsweringSettings
from docqa.db.models import Turn
from docqa.db.repositories import ConversationRepository
from docqa.llm.base import LLMClient, LLMResponseError
from docqa.retrieval.search import SearchHit
from docqa.telemetry import dropped_citations, question_duration, question_wait

log = structlog.get_logger()

NOT_FOUND = "I could not find an answer to this in your documents."


class ConversationNotFoundError(Exception):
    pass


class Citation(BaseModel):
    """A copy of the passage an answer is based on.

    When the document is deleted, only the file name and the page are kept.
    """

    document_id: uuid.UUID
    filename: str
    page_number: int | None
    heading: str | None
    content: str | None
    # The exact words that support the answer. Answers from before version 0005 have none.
    quotes: list[str] = []


@dataclass(frozen=True)
class AnswerSearching:
    """The model searches again. Comes only before `AnswerStarted`, and possibly several times."""

    queries: list[str]


@dataclass(frozen=True)
class AnswerStarted:
    """Comes exactly once, before the text.

    It is final: no later event changes the verdict or the citations.
    """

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


type AnswerEvent = AnswerSearching | AnswerStarted | AnswerText | AnswerFinished


@dataclass
class _Question:
    """Measures one question. The outcome stays "abandoned" if the reader leaves early."""

    start: float = field(default_factory=time.perf_counter)
    outcome: Literal["answered", "not_found", "failed", "abandoned"] = "abandoned"

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    @contextmanager
    def measured(self) -> Iterator[None]:
        try:
            yield
        except Exception:
            self.outcome = "failed"
            raise
        finally:
            question_duration.record(self.elapsed(), {"outcome": self.outcome})


class AnswerService:
    def __init__(
        self,
        conversations: ConversationRepository,
        strategy: SearchStrategy,
        llm: LLMClient,
        settings: AnsweringSettings,
    ) -> None:
        self._conversations = conversations
        self._strategy = strategy
        self._llm = llm
        self._settings = settings

    async def ask(
        self, owner_id: uuid.UUID, conversation_id: uuid.UUID, question: str
    ) -> AsyncGenerator[AnswerEvent]:
        """Raises ConversationNotFoundError or an LLMError. Nothing is stored in that case."""
        if await self._conversations.get(conversation_id, owner_id) is None:
            raise ConversationNotFoundError
        measurement = _Question()
        with measurement.measured():
            async with aclosing(
                self._answer(owner_id, conversation_id, question, measurement)
            ) as events:
                async for event in events:
                    yield event

    async def _answer(
        self,
        owner_id: uuid.UUID,
        conversation_id: uuid.UUID,
        question: str,
        measurement: _Question,
    ) -> AsyncGenerator[AnswerEvent]:
        history = await self._conversations.list_turns(
            conversation_id, owner_id, last=self._settings.history_turns
        )
        standalone = await self._make_standalone(question, history)

        passages: Sequence[SearchHit] = []
        searches = 0
        async with aclosing(self._strategy.search(owner_id, standalone)) as rounds:
            async for found in rounds:
                if searches:
                    yield AnswerSearching(found.queries)
                searches += len(found.queries)
                passages = found.passages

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
                        question_wait.record(measurement.elapsed())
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
            question_wait.record(measurement.elapsed())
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
        measurement.outcome = "answered" if citations else "not_found"
        log.info(
            "question_answered",
            answerable=turn.answerable,
            searches=searches,
            passages=len(passages),
            citations=len(citations),
            duration_ms=round(measurement.elapsed() * 1000, 1),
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
        """Keep the quotes that really are in a supplied passage. None left means no answer."""
        if not evidence.answerable:
            return []
        # The heading is part of what the model was given.
        texts = [f"{p.heading}\n{p.content}" if p.heading else p.content for p in passages]
        quotes: dict[int, list[str]] = {}
        dropped = 0
        for citation in evidence.citations:
            quote = _storable(citation.quote)
            # The named passage comes first. The words are the proof: a wrong number is corrected.
            order = sorted(range(len(texts)), key=lambda index: index != citation.passage - 1)
            found = next((index for index in order if contains_quote(texts[index], quote)), None)
            if found is None:
                dropped += 1
            else:
                quotes.setdefault(found, []).append(quote)
        dropped_citations.add(dropped)
        if dropped or not quotes:
            log.warning("bad_citations", dropped=dropped, kept=len(quotes))
        return [
            Citation(
                document_id=passage.document_id,
                filename=passage.filename,
                page_number=passage.page_number,
                heading=passage.heading,
                content=passage.content,
                quotes=list(dict.fromkeys(cited)),
            )
            for passage, cited in ((passages[index], q) for index, q in quotes.items())
        ]


def _storable(text: str) -> str:
    # PostgreSQL cannot store this character in a text column.
    return text.replace("\x00", "")
