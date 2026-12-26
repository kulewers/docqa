"""In-memory stand-ins for the container's dependencies."""

import uuid
from collections.abc import AsyncGenerator, Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel

from docqa.answering.service import AnswerService
from docqa.answering.strategies import create_strategy
from docqa.auth.service import AuthService
from docqa.config import AnsweringSettings, AuthSettings
from docqa.container import Container
from docqa.db.models import (
    Chunk,
    Conversation,
    Document,
    DocumentStatus,
    LoginSession,
    Turn,
    User,
)
from docqa.db.repositories import (
    ConversationRepository,
    DocumentRepository,
    DuplicateError,
    UserRepository,
)
from docqa.embeddings.base import DIMENSIONS, Embedder, Vector
from docqa.ingestion.jobs import JobQueue, QueueUnavailableError
from docqa.ingestion.passages import Passage
from docqa.ingestion.service import DocumentService
from docqa.ingestion.storage import FileStorage
from docqa.llm.base import LLMClient, Message
from docqa.retrieval.retriever import Retriever
from docqa.retrieval.search import SearchHit

MAX_UPLOAD_BYTES = 1000


class FakeLLM(LLMClient):
    """Returns prepared replies in order. An exception among them is raised."""

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.replies: list[BaseModel | Exception] = []
        self.streams: list[list[BaseModel | str | Exception]] = []
        self.prompts: list[str] = []
        # How many parts of the current stream have been read, and whether it was closed.
        self.parts_read = 0
        self.stream_closed = False

    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        self.prompts.append(messages[-1].content)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, output)
        return reply

    async def stream[H: BaseModel](
        self, messages: list[Message], head: type[H]
    ) -> AsyncGenerator[H | str]:
        self.prompts.append(messages[-1].content)
        self.parts_read, self.stream_closed = 0, False
        try:
            for part in self.streams.pop(0):
                self.parts_read += 1
                if isinstance(part, Exception):
                    raise part
                assert isinstance(part, head | str)
                yield part
        finally:
            self.stream_closed = True

    async def is_available(self) -> bool:
        return self.available

    async def aclose(self) -> None:
        pass


class FakeDatabase:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available

    async def is_available(self) -> bool:
        return self.available


class InMemoryUserRepository(UserRepository):
    def __init__(self) -> None:
        self._users: dict[uuid.UUID, User] = {}
        self._sessions: dict[str, LoginSession] = {}

    async def add(self, user: User) -> None:
        if await self.get_by_email(user.email):
            raise DuplicateError
        user.id = uuid.uuid4()
        self._users[user.id] = user

    async def get_by_email(self, email: str) -> User | None:
        return next((u for u in self._users.values() if u.email == email), None)

    async def add_session(self, session: LoginSession, now: datetime) -> None:
        self._sessions[session.token_hash] = session

    async def get_by_session(self, token_hash: str, now: datetime) -> User | None:
        session = self._sessions.get(token_hash)
        if session is None or session.expires_at <= now:
            return None
        return self._users[session.user_id]

    async def delete_session(self, token_hash: str) -> None:
        self._sessions.pop(token_hash, None)


class InMemoryDocumentRepository(DocumentRepository):
    def __init__(self) -> None:
        self.documents: dict[uuid.UUID, Document] = {}
        self.chunks: dict[uuid.UUID, list[Chunk]] = {}

    async def add(self, document: Document) -> None:
        if await self.get_by_hash(document.sha256, document.owner_id):
            raise DuplicateError
        document.attempts = 0
        document.created_at = datetime.now(UTC)
        self.documents[document.id] = document

    async def get(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Document | None:
        document = self.documents.get(document_id)
        return document if document and document.owner_id == owner_id else None

    async def get_by_hash(self, sha256: str, owner_id: uuid.UUID) -> Document | None:
        owned = await self.list_all(owner_id)
        return next((d for d in owned if d.sha256 == sha256), None)

    async def list_all(self, owner_id: uuid.UUID) -> Sequence[Document]:
        return [d for d in reversed(self.documents.values()) if d.owner_id == owner_id]

    async def list_chunks(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Sequence[Chunk]:
        return self.chunks.get(document_id, []) if await self.get(document_id, owner_id) else []

    async def delete(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
        if await self.get(document_id, owner_id) is None:
            return False
        del self.documents[document_id]
        return True

    async def begin_processing(self, document_id: uuid.UUID) -> Document | None:
        document = self.documents.get(document_id)
        if document is None or document.status in (DocumentStatus.READY, DocumentStatus.FAILED):
            return None
        document.status = DocumentStatus.PROCESSING
        document.attempts += 1
        return document

    async def finish(
        self,
        document_id: uuid.UUID,
        passages: Sequence[Passage],
        embeddings: Sequence[Vector],
        embedding_model: str,
    ) -> None:
        self.documents[document_id].embedding_model = embedding_model
        self.documents[document_id].status = DocumentStatus.READY
        self.chunks[document_id] = [
            Chunk(
                id=uuid.uuid4(),
                document_id=document_id,
                ordinal=ordinal,
                content=passage.text,
                page_number=passage.page_number,
                heading=passage.heading,
                embedding=embedding,
            )
            for ordinal, (passage, embedding) in enumerate(zip(passages, embeddings, strict=True))
        ]

    async def fail(self, document_id: uuid.UUID, error: str) -> None:
        self.documents[document_id].status = DocumentStatus.FAILED
        self.documents[document_id].error = error

    async def reset_outdated(self, embedding_model: str) -> Sequence[uuid.UUID]:
        raise NotImplementedError


class InMemoryConversationRepository(ConversationRepository):
    def __init__(self) -> None:
        self.conversations: dict[uuid.UUID, Conversation] = {}
        self.turns: list[Turn] = []

    async def add(self, conversation: Conversation) -> None:
        conversation.created_at = datetime.now(UTC)
        self.conversations[conversation.id] = conversation

    async def get(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> Conversation | None:
        conversation = self.conversations.get(conversation_id)
        return conversation if conversation and conversation.owner_id == owner_id else None

    async def list_all(self, owner_id: uuid.UUID) -> Sequence[Conversation]:
        return [c for c in reversed(self.conversations.values()) if c.owner_id == owner_id]

    async def list_turns(
        self, conversation_id: uuid.UUID, owner_id: uuid.UUID, last: int | None = None
    ) -> Sequence[Turn]:
        if await self.get(conversation_id, owner_id) is None:
            return []
        turns = [t for t in self.turns if t.conversation_id == conversation_id]
        return turns if last is None else turns[-last:]

    async def add_turn(self, turn: Turn, owner_id: uuid.UUID) -> bool:
        conversation = await self.get(turn.conversation_id, owner_id)
        if conversation is None:
            return False
        turn.ordinal = len(await self.list_turns(conversation.id, owner_id))
        turn.created_at = datetime.now(UTC)
        conversation.title = conversation.title or turn.question
        self.turns.append(turn)
        return True

    async def delete(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
        if await self.get(conversation_id, owner_id) is None:
            return False
        del self.conversations[conversation_id]
        self.turns = [t for t in self.turns if t.conversation_id != conversation_id]
        return True


class FakeEmbedder(Embedder):
    def __init__(self) -> None:
        self.texts: list[str] = []

    @property
    def model(self) -> str:
        return "fake-model"

    async def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        self.texts.extend(texts)
        return [[1.0] * DIMENSIONS for _ in texts]

    async def embed_query(self, text: str) -> Vector:
        return [1.0] * DIMENSIONS


class FakeRetriever(Retriever):
    def __init__(self) -> None:
        self.hits: list[SearchHit] = []
        # Other passages for some queries.
        self.hits_for: dict[str, list[SearchHit]] = {}
        self.calls: list[tuple[uuid.UUID, str, int]] = []

    async def retrieve(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        self.calls.append((owner_id, query, limit))
        return self.hits_for.get(query, self.hits)


class InMemoryFileStorage(FileStorage):
    def __init__(self) -> None:
        self.files: dict[uuid.UUID, bytes] = {}

    async def save(self, document_id: uuid.UUID, content: bytes) -> None:
        self.files[document_id] = content

    async def load(self, document_id: uuid.UUID) -> bytes:
        return self.files[document_id]

    async def delete(self, document_id: uuid.UUID) -> None:
        self.files.pop(document_id, None)


class FakeJobQueue(JobQueue):
    def __init__(self) -> None:
        self.available = True
        self.queued: list[uuid.UUID] = []

    async def process_document(self, document_id: uuid.UUID) -> None:
        if not self.available:
            raise QueueUnavailableError
        self.queued.append(document_id)


class Fakes:
    """A container of fakes, with the parts that tests inspect kept in reach."""

    def __init__(
        self,
        *,
        llm_up: bool = True,
        database_up: bool = True,
        registration_open: bool = True,
        search: Literal["single", "agentic"] = "single",
    ) -> None:
        self.documents = InMemoryDocumentRepository()
        self.storage = InMemoryFileStorage()
        self.jobs = FakeJobQueue()
        self.embedder = FakeEmbedder()
        self.retriever = FakeRetriever()
        self.conversations = InMemoryConversationRepository()
        self.llm = FakeLLM(available=llm_up)
        answering = AnsweringSettings(search=search, passages=3, history_turns=2)
        auth_settings = AuthSettings(registration_open=registration_open, cookie_secure=False)
        self.container = Container(
            llm=self.llm,
            database=FakeDatabase(available=database_up),
            documents=self.documents,
            document_service=DocumentService(
                self.documents, self.storage, self.jobs, MAX_UPLOAD_BYTES
            ),
            retriever=self.retriever,
            conversations=self.conversations,
            answers=AnswerService(
                self.conversations,
                create_strategy(answering, self.retriever, self.llm),
                self.llm,
                answering,
            ),
            auth=AuthService(InMemoryUserRepository(), auth_settings),
            auth_settings=auth_settings,
        )
