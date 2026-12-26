"""Runs the application's own code on the documents, in a database that is thrown away."""

import asyncio
import subprocess
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from testcontainers.community.postgres import PostgresContainer

from docqa.answering.service import (
    AnswerFinished,
    AnswerSearching,
    AnswerService,
    AnswerStarted,
    Citation,
)
from docqa.answering.strategies import create_strategy
from docqa.config import AnsweringSettings, ChunkingSettings, DatabaseSettings, EmbeddingSettings
from docqa.db.database import Database
from docqa.db.models import Conversation, Document, Turn, User
from docqa.db.repositories import (
    PostgresConversationRepository,
    PostgresDocumentRepository,
    PostgresUserRepository,
)
from docqa.embeddings.onnx import OnnxEmbedder
from docqa.ingestion.chunking import SentenceChunker
from docqa.ingestion.parsing import default_parsers, detect_media_type
from docqa.ingestion.service import DocumentProcessor
from docqa.ingestion.storage import FileStorage
from docqa.llm.base import LLMClient, LLMError
from docqa.retrieval.retriever import (
    HybridRetriever,
    KeywordRetriever,
    Retriever,
    VectorRetriever,
)
from docqa.retrieval.search import PostgresChunkSearch
from evaluation.documents import DOCUMENTS
from evaluation.questions import Question

BACKEND = Path(__file__).parents[1]
IMAGE = "docqa-database"


class _Files(FileStorage):
    def __init__(self) -> None:
        self.files: dict[uuid.UUID, bytes] = {}

    async def save(self, document_id: uuid.UUID, content: bytes) -> None:
        self.files[document_id] = content

    async def load(self, document_id: uuid.UUID) -> bytes:
        return self.files[document_id]

    async def delete(self, document_id: uuid.UUID) -> None:
        self.files.pop(document_id, None)


@dataclass(frozen=True)
class AnswerResult:
    question: Question
    answered: bool
    cites_evidence: bool
    has_facts: bool
    text: str
    quotes: list[str]
    searches: list[str]
    seconds: float
    error: str | None = None

    @property
    def correct(self) -> bool:
        if self.error:
            return False
        if not self.question.answerable:
            return not self.answered
        return self.answered and self.cites_evidence and self.has_facts


class Pipeline:
    def __init__(self, database: Database, owner_id: uuid.UUID, embedder: OnnxEmbedder) -> None:
        search = PostgresChunkSearch(database)
        self._owner_id = owner_id
        self._conversations = PostgresConversationRepository(database)
        by_meaning, by_keywords = VectorRetriever(embedder, search), KeywordRetriever(search)
        self.retrievers: dict[str, Retriever] = {
            "vectors": by_meaning,
            "keywords": by_keywords,
            "hybrid": HybridRetriever(by_meaning, by_keywords),
        }

    async def find(
        self, retriever: Retriever, questions: Sequence[Question], limit: int
    ) -> list[int | None]:
        """For each question, the position at which all of its parts are found."""
        positions = []
        for question in questions:
            hits = await retriever.retrieve(self._owner_id, question.question, limit)
            positions.append(question.found_at((h.content, h.heading) for h in hits))
        return positions

    async def answer(
        self, llm: LLMClient, question: Question, settings: AnsweringSettings
    ) -> AnswerResult:
        """Ask in a conversation of its own, exactly as the API does."""
        service = AnswerService(
            self._conversations,
            create_strategy(settings, self.retrievers["hybrid"], llm),
            llm,
            settings,
        )
        conversation = Conversation(id=uuid.uuid4(), owner_id=self._owner_id)
        await self._conversations.add(conversation)
        if question.history:
            await self._conversations.add_turn(
                Turn(
                    id=uuid.uuid4(),
                    conversation_id=conversation.id,
                    question=question.history.question,
                    standalone_question=question.history.question,
                    answerable=False,  # Only its text matters here, and it cites nothing.
                    answer=question.history.answer,
                    citations=[],
                ),
                self._owner_id,
            )

        start = time.perf_counter()
        citations: list[Citation] = []
        turn: Turn | None = None
        searches: list[str] = []
        error = None
        try:
            async for event in service.ask(self._owner_id, conversation.id, question.question):
                match event:
                    case AnswerSearching():
                        searches += event.queries
                    case AnswerStarted():
                        citations = event.citations
                        searches.insert(0, event.standalone_question)
                    case AnswerFinished():
                        turn = event.turn
        except LLMError as exc:
            error = f"{type(exc).__name__}: {exc}"
        text = turn.answer if turn else ""
        return AnswerResult(
            question=question,
            answered=bool(citations),
            cites_evidence=question.found_at((c.content or "", c.heading) for c in citations)
            is not None,
            has_facts=question.has_facts(text),
            text=text,
            quotes=[quote for citation in citations for quote in citation.quotes],
            searches=searches,
            seconds=time.perf_counter() - start,
            error=error,
        )


@asynccontextmanager
async def open_pipeline() -> AsyncIterator[Pipeline]:
    build = ["docker", "build", "--quiet", "--tag", IMAGE, str(BACKEND.parent / "database")]
    await asyncio.to_thread(subprocess.run, build, check=True, capture_output=True)
    with PostgresContainer(IMAGE, driver="asyncpg") as postgres:
        config = Config(BACKEND / "alembic.ini")
        config.attributes["url"] = url = postgres.get_connection_url()
        await asyncio.to_thread(command.upgrade, config, "head")
        database = Database(DatabaseSettings(url=SecretStr(url)))
        try:
            owner = User(email="evaluation@example.com", password_hash="")
            await PostgresUserRepository(database).add(owner)
            embedder = OnnxEmbedder(EmbeddingSettings())
            await _ingest(database, owner.id, embedder)
            yield Pipeline(database, owner.id, embedder)
        finally:
            await database.aclose()


async def _ingest(database: Database, owner_id: uuid.UUID, embedder: OnnxEmbedder) -> None:
    documents, files = PostgresDocumentRepository(database), _Files()
    processor = DocumentProcessor(
        documents, files, default_parsers(), SentenceChunker(ChunkingSettings()), embedder
    )
    for source in DOCUMENTS:
        content = source.load()
        document = Document(
            id=uuid.uuid4(),
            owner_id=owner_id,
            filename=source.filename,
            media_type=detect_media_type(source.filename, content),
            sha256=source.sha256,
        )
        await documents.add(document)
        await files.save(document.id, content)
        await processor.process(document.id)
