"""Finds the passages that can answer a question."""

import asyncio
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import replace

from docqa.embeddings.base import Embedder
from docqa.retrieval.search import ChunkSearch, SearchHit
from docqa.telemetry import span


class Retriever(ABC):
    @abstractmethod
    async def retrieve(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        """The best passages from this owner's documents, best first."""


class VectorRetriever(Retriever):
    """Compares meanings, so "How heavy is it?" finds "The pump weighs 14 kg"."""

    def __init__(self, embedder: Embedder, search: ChunkSearch) -> None:
        self._embedder = embedder
        self._search = search

    async def retrieve(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        vector = await self._embedder.embed_query(query)
        return await self._search.by_vector(owner_id, vector, self._embedder.model, limit)


class KeywordRetriever(Retriever):
    """Compares words, so "E-42" finds exactly that error code and not a similar one."""

    def __init__(self, search: ChunkSearch) -> None:
        self._search = search

    async def retrieve(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        return await self._search.by_keywords(owner_id, query, limit)


class HybridRetriever(Retriever):
    """Merges the rankings of several retrievers with reciprocal rank fusion.

    Their scores have different scales and cannot be added. Positions can: a passage earns
    1 / (60 + position) in each ranking, so being good in both beats being the best in one.
    """

    # From the paper that introduced the method. Larger values make the top positions less special.
    _DAMPING = 60
    # How much of each ranking takes part. With more, passages that are mediocre in both rankings
    # push out one that is the best in a single ranking. Measured with `python -m evaluation`.
    _CANDIDATES = 10

    def __init__(self, *retrievers: Retriever) -> None:
        self._retrievers = retrievers

    async def retrieve(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        candidates = max(limit, self._CANDIDATES)
        with span("search"):
            rankings = await asyncio.gather(
                *(retriever.retrieve(owner_id, query, candidates) for retriever in self._retrievers)
            )
        hits: dict[uuid.UUID, SearchHit] = {}
        scores: dict[uuid.UUID, float] = {}
        for ranking in rankings:
            for position, hit in enumerate(ranking, start=1):
                hits.setdefault(hit.chunk_id, hit)
                scores[hit.chunk_id] = scores.get(hit.chunk_id, 0) + 1 / (self._DAMPING + position)
        # Sorting is stable, so on a tie the retriever that was passed first wins.
        best = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:limit]
        return [replace(hits[chunk_id], score=scores[chunk_id]) for chunk_id in best]
