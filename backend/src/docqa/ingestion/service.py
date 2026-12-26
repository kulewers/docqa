"""Ingestion in two halves: DocumentService runs in the API, DocumentProcessor in the worker."""

import hashlib
import time
import uuid
from pathlib import PureWindowsPath
from typing import Literal

import structlog

from docqa.db.models import Document, DocumentStatus
from docqa.db.repositories import DocumentRepository, DuplicateError
from docqa.embeddings.base import Embedder
from docqa.ingestion.chunking import Chunker
from docqa.ingestion.jobs import JobQueue
from docqa.ingestion.parsing import DocumentParseError, ParserRegistry, detect_media_type
from docqa.ingestion.passages import Passage
from docqa.ingestion.storage import FileStorage
from docqa.telemetry import document_duration, span

log = structlog.get_logger()

MAX_ATTEMPTS = 3


class FileTooLargeError(Exception):
    pass


class DocumentService:
    def __init__(
        self,
        documents: DocumentRepository,
        storage: FileStorage,
        jobs: JobQueue,
        max_upload_bytes: int,
    ) -> None:
        self._documents = documents
        self._storage = storage
        self._jobs = jobs
        self._max_upload_bytes = max_upload_bytes

    async def upload(
        self, owner_id: uuid.UUID, filename: str, content: bytes
    ) -> tuple[Document, bool]:
        """Return the document, and whether it is new. The same file gives the same document."""
        if len(content) > self._max_upload_bytes:
            raise FileTooLargeError
        document = Document(
            id=uuid.uuid4(),
            owner_id=owner_id,
            filename=self._clean_filename(filename),
            media_type=detect_media_type(filename, content),
            sha256=hashlib.sha256(content).hexdigest(),
            status=DocumentStatus.PENDING,
        )
        try:
            await self._documents.add(document)
        except DuplicateError:
            existing = await self._documents.get_by_hash(document.sha256, owner_id)
            if existing is None:  # Deleted in the instant between the two queries.
                raise
            return existing, False

        try:
            await self._storage.save(document.id, content)
            await self._jobs.process_document(document.id)
        except Exception:
            # Leave nothing behind, so the user can simply try again.
            await self.delete(document.id, owner_id)
            raise
        return document, True

    async def delete(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
        if not await self._documents.delete(document_id, owner_id):
            return False
        await self._storage.delete(document_id)
        return True

    @staticmethod
    def _clean_filename(filename: str) -> str:
        # PureWindowsPath understands both / and \ as separators.
        name = PureWindowsPath(filename).name
        return "".join(c for c in name if c.isprintable())[:255] or "untitled"


class DocumentProcessor:
    """Safe to run twice for one document, because the queue may deliver a job more than once."""

    def __init__(
        self,
        documents: DocumentRepository,
        storage: FileStorage,
        parsers: ParserRegistry,
        chunker: Chunker,
        embedder: Embedder,
    ) -> None:
        self._documents = documents
        self._storage = storage
        self._parsers = parsers
        self._chunker = chunker
        self._embedder = embedder

    async def process(self, document_id: uuid.UUID) -> None:
        start = time.perf_counter()
        outcome = "interrupted"  # By an error or the time limit. The worker decides what is next.
        try:
            outcome = await self._process(document_id)
        finally:
            document_duration.record(time.perf_counter() - start, {"outcome": outcome})

    async def _process(self, document_id: uuid.UUID) -> Literal["ready", "failed", "skipped"]:
        document = await self._documents.begin_processing(document_id)
        if document is None:
            log.info("document_skipped")
            return "skipped"
        if document.attempts > MAX_ATTEMPTS:
            await self.fail(document_id, "Processing failed repeatedly.")
            return "failed"
        try:
            content = await self._storage.load(document_id)
            with span("parse", bytes=len(content)):
                passages = self._parsers.parse(document.media_type, content)
        except DocumentParseError as exc:
            # Trying again would give the same result, so this ends here.
            await self.fail(document_id, str(exc))
            return "failed"
        with span("chunk", passages=len(passages)):
            chunks = self._chunker.chunk(passages)
        embeddings = await self._embedder.embed_passages([self._searchable(c) for c in chunks])
        await self._documents.finish(document_id, chunks, embeddings, self._embedder.model)
        log.info("document_ready", passages=len(passages), chunks=len(chunks))
        return "ready"

    @staticmethod
    def _searchable(chunk: Passage) -> str:
        """ "Run it." means little alone, but a lot under the heading "Setup > Linux"."""
        return f"{chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text

    async def fail(self, document_id: uuid.UUID, error: str) -> None:
        await self._documents.fail(document_id, error)
        log.warning("document_failed", error=error)
