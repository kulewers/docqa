"""Decides which searches to run for one question."""

import asyncio
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass

import structlog

from docqa.answering.prompts import SearchPlan, plan_messages
from docqa.config import AnsweringSettings
from docqa.llm.base import LLMClient, LLMResponseError
from docqa.retrieval.retriever import Retriever
from docqa.retrieval.search import SearchHit

log = structlog.get_logger()


@dataclass(frozen=True)
class SearchRound:
    queries: list[str]
    # Everything found so far, not only in this round.
    passages: Sequence[SearchHit]


class SearchStrategy(ABC):
    @abstractmethod
    def search(self, owner_id: uuid.UUID, question: str) -> AsyncGenerator[SearchRound]:
        """Yields at least one round. The passages of the last one are for the answer."""


class SingleSearch(SearchStrategy):
    """Searches once, with the question itself."""

    def __init__(self, retriever: Retriever, passages: int) -> None:
        self._retriever = retriever
        self._passages = passages

    async def search(self, owner_id: uuid.UUID, question: str) -> AsyncGenerator[SearchRound]:
        hits = await self._retriever.retrieve(owner_id, question, self._passages)
        yield SearchRound([question], hits)


class AgenticSearch(SearchStrategy):
    """The model reads what was found, and searches again for what is still missing.

    The model only chooses the words. It cannot choose the owner, the number of searches or how much
    is read, because the passages it reads may try to influence it.
    """

    _MAX_QUERIES = 3
    _MAX_QUERY_CHARS = 200

    def __init__(self, retriever: Retriever, llm: LLMClient, settings: AnsweringSettings) -> None:
        self._retriever = retriever
        self._llm = llm
        self._passages = settings.passages
        self._max_rounds = settings.max_rounds
        self._extra_passages = settings.extra_passages

    async def search(self, owner_id: uuid.UUID, question: str) -> AsyncGenerator[SearchRound]:
        # The first search needs no plan: for most questions it is already enough.
        found = {
            hit.chunk_id: hit
            for hit in await self._retriever.retrieve(owner_id, question, self._passages)
        }
        asked = [question]
        yield SearchRound([question], list(found.values()))

        for _ in range(self._max_rounds - 1):
            queries = await self._plan(question, list(found.values()), asked)
            if not queries:
                return
            asked += queries
            rankings = await asyncio.gather(
                *(self._retriever.retrieve(owner_id, q, self._extra_passages) for q in queries)
            )
            new = {hit.chunk_id: hit for hits in rankings for hit in hits} | found
            if len(new) == len(found):
                return  # The documents have nothing more, so asking again would not help.
            # Earlier passages stay in front, because they match the whole question.
            found |= new
            yield SearchRound(queries, list(found.values()))

    async def _plan(
        self, question: str, passages: Sequence[SearchHit], asked: Sequence[str]
    ) -> list[str]:
        """New queries, or none if the passages are enough."""
        try:
            plan = await self._llm.generate(plan_messages(question, passages, asked), SearchPlan)
        except LLMResponseError as exc:
            # The first passages may still be enough for an answer.
            log.warning("search_plan_failed", error=str(exc))
            return []
        seen = {_normalize(query) for query in asked}
        queries: list[str] = []
        for query in plan.queries:
            query = query.replace("\x00", "").strip()[: self._MAX_QUERY_CHARS]
            if query and _normalize(query) not in seen:
                seen.add(_normalize(query))
                queries.append(query)
        return queries[: self._MAX_QUERIES]


def _normalize(query: str) -> str:
    return " ".join(query.casefold().split())


def create_strategy(
    settings: AnsweringSettings, retriever: Retriever, llm: LLMClient
) -> SearchStrategy:
    match settings.search:
        case "single":
            return SingleSearch(retriever, settings.passages)
        case "agentic":
            return AgenticSearch(retriever, llm, settings)
