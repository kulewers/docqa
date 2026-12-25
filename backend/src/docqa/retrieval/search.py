"""The search queries, written as SQL so that nothing about the ranking is hidden."""

import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import text

from docqa.db.database import Database
from docqa.embeddings.base import Vector


@dataclass(frozen=True)
class SearchHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    content: str
    page_number: int | None
    heading: str | None
    score: float


class ChunkSearch(ABC):
    @abstractmethod
    async def by_vector(
        self, owner_id: uuid.UUID, vector: Vector, embedding_model: str, limit: int
    ) -> Sequence[SearchHit]:
        """The closest chunks first. The score is the cosine similarity, at most 1."""

    @abstractmethod
    async def by_keywords(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        """Chunks that share words with the query, best first. The score is BM25, and above 0."""


# <=> is pgvector's cosine distance: 0 for the same direction, 1 for unrelated, 2 for opposite.
#
# There is deliberately no approximate index (HNSW). The owner filter leaves few enough rows to
# compare them all, which is exact. An index is searched before that filter applies, so it could
# miss results of a user who owns a small part of the table.
BY_VECTOR = text("""
    SELECT c.id AS chunk_id,
           c.document_id,
           d.filename,
           c.content,
           c.page_number,
           c.heading,
           1 - (c.embedding <=> q.vector) AS score
    FROM chunks AS c
    JOIN documents AS d ON d.id = c.document_id
    CROSS JOIN (SELECT CAST(CAST(:vector AS text) AS vector) AS vector) AS q
    WHERE d.owner_id = :owner_id
      AND d.embedding_model = :embedding_model
    ORDER BY c.embedding <=> q.vector, c.id
    LIMIT :limit
""")


# <@> is pg_textsearch's BM25 score, negated so that the best match sorts first. Rare words count
# more than common ones, and words such as "the" are ignored. The expression must be the one that
# the index ix_chunks_bm25 is built on.
#
# The owner filter is applied while the index is read, until enough rows are found, so nothing is
# missed. How rare a word is, however, is counted over the chunks of all users.
BY_KEYWORDS = text("""
    SELECT chunk_id, document_id, filename, content, page_number, heading, -distance AS score
    FROM (
        SELECT c.id AS chunk_id,
               c.document_id,
               d.filename,
               c.content,
               c.page_number,
               c.heading,
               (coalesce(c.heading, '') || ' ' || c.content)
                   <@> to_bm25query(CAST(:query AS text), 'ix_chunks_bm25') AS distance
        FROM chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        WHERE d.owner_id = :owner_id
        ORDER BY distance
        LIMIT :limit
    ) AS ranked
    WHERE distance < 0
    ORDER BY distance, chunk_id
""")


class PostgresChunkSearch(ChunkSearch):
    def __init__(self, database: Database) -> None:
        self._database = database

    async def by_vector(
        self, owner_id: uuid.UUID, vector: Vector, embedding_model: str, limit: int
    ) -> Sequence[SearchHit]:
        async with self._database.transaction() as session:
            rows = await session.execute(
                BY_VECTOR,
                {
                    "vector": str(vector),
                    "owner_id": owner_id,
                    "embedding_model": embedding_model,
                    "limit": limit,
                },
            )
            return [SearchHit(**row) for row in rows.mappings()]

    async def by_keywords(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        async with self._database.transaction() as session:
            rows = await session.execute(
                BY_KEYWORDS, {"query": query, "owner_id": owner_id, "limit": limit}
            )
            return [SearchHit(**row) for row in rows.mappings()]
