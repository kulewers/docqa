"""Keeps the original files. An S3 version for EC2 would be another subclass."""

import asyncio
import uuid
from abc import ABC, abstractmethod
from pathlib import Path


class FileStorage(ABC):
    @abstractmethod
    async def save(self, document_id: uuid.UUID, content: bytes) -> None: ...

    @abstractmethod
    async def load(self, document_id: uuid.UUID) -> bytes: ...

    @abstractmethod
    async def delete(self, document_id: uuid.UUID) -> None:
        """Does nothing if the file does not exist."""


class LocalFileStorage(FileStorage):
    """Files are named by document ID, so a user's file name never becomes a path on disk."""

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self._root = root

    async def save(self, document_id: uuid.UUID, content: bytes) -> None:
        await asyncio.to_thread(self._path(document_id).write_bytes, content)

    async def load(self, document_id: uuid.UUID) -> bytes:
        return await asyncio.to_thread(self._path(document_id).read_bytes)

    async def delete(self, document_id: uuid.UUID) -> None:
        await asyncio.to_thread(self._path(document_id).unlink, missing_ok=True)

    def _path(self, document_id: uuid.UUID) -> Path:
        return self._root / str(document_id)
