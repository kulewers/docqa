"""Turns text into vectors, so that texts with a similar meaning end up close together."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

# Fixed by the database column. A model with another size needs a migration.
DIMENSIONS = 384

type Vector = list[float]


class Embedder(ABC):
    @property
    @abstractmethod
    def model(self) -> str:
        """Stored with each document, because vectors from different models cannot be compared."""

    @abstractmethod
    async def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """One vector of length 1 for each text, in the same order."""

    @abstractmethod
    async def embed_query(self, text: str) -> Vector: ...
