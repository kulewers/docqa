"""The composition root: the one place where concrete classes are chosen and connected."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

from docqa.answering.service import AnswerService
from docqa.answering.strategies import create_strategy
from docqa.auth.service import AuthService
from docqa.config import (
    AnsweringSettings,
    AuthSettings,
    ChunkingSettings,
    DatabaseSettings,
    EmbeddingSettings,
    QueueSettings,
    Settings,
    StorageSettings,
)
from docqa.db.database import Database
from docqa.db.repositories import (
    ConversationRepository,
    DocumentRepository,
    PostgresConversationRepository,
    PostgresDocumentRepository,
    PostgresUserRepository,
)
from docqa.embeddings.base import Embedder
from docqa.embeddings.onnx import OnnxEmbedder
from docqa.ingestion.chunking import SentenceChunker
from docqa.ingestion.jobs import CeleryJobQueue, create_celery
from docqa.ingestion.parsing import default_parsers
from docqa.ingestion.service import DocumentProcessor, DocumentService
from docqa.ingestion.storage import LocalFileStorage
from docqa.llm.base import LLMClient
from docqa.llm.providers import create_llm
from docqa.retrieval.retriever import (
    HybridRetriever,
    KeywordRetriever,
    Retriever,
    VectorRetriever,
)
from docqa.retrieval.search import PostgresChunkSearch


class HealthProbe(Protocol):
    async def is_available(self) -> bool: ...


@dataclass(frozen=True)
class Container:
    """Everything the API needs."""

    llm: LLMClient
    database: HealthProbe
    documents: DocumentRepository
    document_service: DocumentService
    retriever: Retriever
    conversations: ConversationRepository
    answers: AnswerService
    auth: AuthService
    auth_settings: AuthSettings


@asynccontextmanager
async def open_container(
    settings: Settings,
    database_settings: DatabaseSettings,
    storage_settings: StorageSettings,
    queue_settings: QueueSettings,
    auth_settings: AuthSettings,
    embedding_settings: EmbeddingSettings,
    answering_settings: AnsweringSettings,
) -> AsyncIterator[Container]:
    embedder = OnnxEmbedder(embedding_settings)
    llm = create_llm(settings.llm)
    database = Database(database_settings)
    documents = PostgresDocumentRepository(database)
    conversations = PostgresConversationRepository(database)
    search = PostgresChunkSearch(database)
    retriever = HybridRetriever(VectorRetriever(embedder, search), KeywordRetriever(search))
    try:
        yield Container(
            llm=llm,
            database=database,
            documents=documents,
            document_service=DocumentService(
                documents,
                LocalFileStorage(storage_settings.path),
                CeleryJobQueue(create_celery(queue_settings)),
                storage_settings.max_upload_bytes,
            ),
            retriever=retriever,
            conversations=conversations,
            answers=AnswerService(
                conversations,
                create_strategy(answering_settings, retriever, llm),
                llm,
                answering_settings,
            ),
            auth=AuthService(PostgresUserRepository(database), auth_settings),
            auth_settings=auth_settings,
        )
    finally:
        await llm.aclose()
        await database.aclose()


@asynccontextmanager
async def open_processor(
    database_settings: DatabaseSettings,
    storage_settings: StorageSettings,
    chunking_settings: ChunkingSettings,
    embedder: Embedder,
) -> AsyncIterator[DocumentProcessor]:
    """Everything the worker needs. It passes the embedder in, to load the model only once."""
    database = Database(database_settings)
    try:
        yield DocumentProcessor(
            PostgresDocumentRepository(database),
            LocalFileStorage(storage_settings.path),
            default_parsers(),
            SentenceChunker(chunking_settings),
            embedder,
        )
    finally:
        await database.aclose()
