"""Finds the passages that can answer a question. Hybrid search will be another subclass."""

import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence

from docqa.embeddings.base import Embedder
from docqa.retrieval.search import ChunkSearch, SearchHit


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
