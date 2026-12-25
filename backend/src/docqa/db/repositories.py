"""Storage. Callers depend on the abstract classes; only this file knows SQL.

Methods that serve a user take `owner_id`, so forgetting the ownership check is a type error.
"""

import json
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from docqa.db.database import Database
from docqa.db.models import (
    Chunk,
    Conversation,
    Document,
    DocumentStatus,
    LoginSession,
    Turn,
    User,
)
from docqa.embeddings.base import Vector
from docqa.ingestion.passages import Passage


class DuplicateError(Exception):
    """A unique value, such as an email address or a file hash, is already stored."""


class UserRepository(ABC):
    @abstractmethod
    async def add(self, user: User) -> None:
        """Raises DuplicateError if the email address is taken."""

    @abstractmethod
    async def get_by_email(self, email: str) -> User | None: ...

    @abstractmethod
    async def add_session(self, session: LoginSession, now: datetime) -> None:
        """Store a login, and drop this user's expired ones."""

    @abstractmethod
    async def get_by_session(self, token_hash: str, now: datetime) -> User | None: ...

    @abstractmethod
    async def delete_session(self, token_hash: str) -> None: ...


class DocumentRepository(ABC):
    @abstractmethod
    async def add(self, document: Document) -> None:
        """Raises DuplicateError if the owner already has this file."""

    @abstractmethod
    async def get(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Document | None: ...

    @abstractmethod
    async def get_by_hash(self, sha256: str, owner_id: uuid.UUID) -> Document | None: ...

    @abstractmethod
    async def list_all(self, owner_id: uuid.UUID) -> Sequence[Document]:
        """Newest first."""

    @abstractmethod
    async def list_chunks(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Sequence[Chunk]:
        """In reading order."""

    @abstractmethod
    async def delete(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
        """Delete the document, its chunks and what conversations quote from it.

        Returns False if the owner has no such document.
        """

    # --- Used by the worker, which acts for the system and not for a user ---

    @abstractmethod
    async def begin_processing(self, document_id: uuid.UUID) -> Document | None:
        """Count one more attempt. Returns None if the document is gone or already finished."""

    @abstractmethod
    async def finish(
        self,
        document_id: uuid.UUID,
        passages: Sequence[Passage],
        embeddings: Sequence[Vector],
        embedding_model: str,
    ) -> None:
        """Replace the chunks and mark the document ready, all or nothing."""

    @abstractmethod
    async def fail(self, document_id: uuid.UUID, error: str) -> None: ...

    @abstractmethod
    async def reset_outdated(self, embedding_model: str) -> Sequence[uuid.UUID]:
        """Mark documents without vectors from this model as pending, and return their IDs."""


class ConversationRepository(ABC):
    @abstractmethod
    async def add(self, conversation: Conversation) -> None: ...

    @abstractmethod
    async def get(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> Conversation | None: ...

    @abstractmethod
    async def list_all(self, owner_id: uuid.UUID) -> Sequence[Conversation]:
        """Newest first."""

    @abstractmethod
    async def list_turns(
        self, conversation_id: uuid.UUID, owner_id: uuid.UUID, last: int | None = None
    ) -> Sequence[Turn]:
        """Oldest first. With `last`, only that many of the newest ones."""

    @abstractmethod
    async def add_turn(self, turn: Turn, owner_id: uuid.UUID) -> bool:
        """Number the turn and store it. Returns False if the owner has no such conversation.

        Text cited from a document that was deleted meanwhile is removed from the turn.
        """

    @abstractmethod
    async def delete(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
        """Returns False if the owner has no such conversation."""


# What is left of a citation when its document is deleted: the file name and the page.
_WITHOUT_TEXT: dict[str, Any] = {"heading": None, "content": None, "quotes": []}

REMOVE_CITED_TEXT = text("""
    UPDATE turns AS t
    SET citations = (
        SELECT jsonb_agg(
            CASE WHEN c.value ->> 'document_id' = CAST(:document_id AS text)
                 THEN c.value || CAST(:without_text AS jsonb)
                 ELSE c.value
            END
            ORDER BY c.position
        )
        FROM jsonb_array_elements(t.citations) WITH ORDINALITY AS c(value, position)
    )
    FROM conversations
    WHERE conversations.id = t.conversation_id
      AND conversations.owner_id = :owner_id
      AND t.citations @> jsonb_build_array(
          jsonb_build_object('document_id', CAST(:document_id AS text))
      )
""")


class PostgresUserRepository(UserRepository):
    def __init__(self, database: Database) -> None:
        self._database = database

    async def add(self, user: User) -> None:
        try:
            async with self._database.transaction() as session:
                session.add(user)
        except IntegrityError as exc:
            if "uq_users_email" in str(exc.orig):
                raise DuplicateError from exc
            raise

    async def get_by_email(self, email: str) -> User | None:
        async with self._database.transaction() as session:
            user: User | None = await session.scalar(select(User).where(User.email == email))
            return user

    async def add_session(self, session: LoginSession, now: datetime) -> None:
        async with self._database.transaction() as db:
            await db.execute(
                delete(LoginSession).where(
                    LoginSession.user_id == session.user_id, LoginSession.expires_at <= now
                )
            )
            db.add(session)

    async def get_by_session(self, token_hash: str, now: datetime) -> User | None:
        async with self._database.transaction() as session:
            user: User | None = await session.scalar(
                select(User)
                .join(LoginSession, LoginSession.user_id == User.id)
                .where(LoginSession.token_hash == token_hash, LoginSession.expires_at > now)
            )
            return user

    async def delete_session(self, token_hash: str) -> None:
        async with self._database.transaction() as session:
            await session.execute(delete(LoginSession).where(LoginSession.token_hash == token_hash))


class PostgresDocumentRepository(DocumentRepository):
    def __init__(self, database: Database) -> None:
        self._database = database

    async def add(self, document: Document) -> None:
        try:
            async with self._database.transaction() as session:
                session.add(document)
        except IntegrityError as exc:
            if "uq_documents_owner_id_sha256" in str(exc.orig):
                raise DuplicateError from exc
            raise

    async def get(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Document | None:
        async with self._database.transaction() as session:
            document: Document | None = await session.scalar(
                select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
            )
            return document

    async def get_by_hash(self, sha256: str, owner_id: uuid.UUID) -> Document | None:
        async with self._database.transaction() as session:
            document: Document | None = await session.scalar(
                select(Document).where(Document.sha256 == sha256, Document.owner_id == owner_id)
            )
            return document

    async def list_all(self, owner_id: uuid.UUID) -> Sequence[Document]:
        async with self._database.transaction() as session:
            result = await session.scalars(
                select(Document)
                .where(Document.owner_id == owner_id)
                .order_by(Document.created_at.desc(), Document.id)
            )
            return result.all()

    async def list_chunks(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Sequence[Chunk]:
        async with self._database.transaction() as session:
            result = await session.scalars(
                select(Chunk)
                .join(Document, Document.id == Chunk.document_id)
                .where(Chunk.document_id == document_id, Document.owner_id == owner_id)
                .order_by(Chunk.ordinal)
            )
            return result.all()

    async def delete(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
        async with self._database.transaction() as session:
            deleted = await session.scalar(
                delete(Document)
                .where(Document.id == document_id, Document.owner_id == owner_id)
                .returning(Document.id)
            )
            if deleted is None:
                return False
            # A second statement, so that it also sees a turn that made the first one wait.
            await session.execute(
                REMOVE_CITED_TEXT,
                {
                    "document_id": str(document_id),
                    "owner_id": owner_id,
                    "without_text": json.dumps(_WITHOUT_TEXT),
                },
            )
            return True

    async def begin_processing(self, document_id: uuid.UUID) -> Document | None:
        async with self._database.transaction() as session:
            document: Document | None = await session.scalar(
                update(Document)
                .where(
                    Document.id == document_id,
                    Document.status.in_([DocumentStatus.PENDING, DocumentStatus.PROCESSING]),
                )
                .values(status=DocumentStatus.PROCESSING, attempts=Document.attempts + 1)
                .returning(Document)
            )
            return document

    async def finish(
        self,
        document_id: uuid.UUID,
        passages: Sequence[Passage],
        embeddings: Sequence[Vector],
        embedding_model: str,
    ) -> None:
        async with self._database.transaction() as session:
            # The row lock makes a second worker on the same document wait for this one.
            document = await session.get(Document, document_id, with_for_update=True)
            if document is None:
                return  # The user deleted it while we were working.
            await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            session.add_all(
                Chunk(
                    document_id=document_id,
                    ordinal=ordinal,
                    content=passage.text,
                    page_number=passage.page_number,
                    heading=passage.heading,
                    embedding=embedding,
                )
                for ordinal, (passage, embedding) in enumerate(
                    zip(passages, embeddings, strict=True)
                )
            )
            document.status = DocumentStatus.READY
            document.embedding_model = embedding_model

    async def fail(self, document_id: uuid.UUID, error: str) -> None:
        async with self._database.transaction() as session:
            await session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(status=DocumentStatus.FAILED, error=error)
            )

    async def reset_outdated(self, embedding_model: str) -> Sequence[uuid.UUID]:
        async with self._database.transaction() as session:
            result = await session.scalars(
                update(Document)
                .where(
                    Document.status.in_([DocumentStatus.PENDING, DocumentStatus.READY]),
                    or_(
                        Document.embedding_model.is_(None),
                        Document.embedding_model != embedding_model,
                    ),
                )
                .values(status=DocumentStatus.PENDING, attempts=0)
                .returning(Document.id)
            )
            return result.all()


class PostgresConversationRepository(ConversationRepository):
    def __init__(self, database: Database) -> None:
        self._database = database

    async def add(self, conversation: Conversation) -> None:
        async with self._database.transaction() as session:
            session.add(conversation)

    async def get(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> Conversation | None:
        async with self._database.transaction() as session:
            conversation: Conversation | None = await session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id, Conversation.owner_id == owner_id
                )
            )
            return conversation

    async def list_all(self, owner_id: uuid.UUID) -> Sequence[Conversation]:
        async with self._database.transaction() as session:
            result = await session.scalars(
                select(Conversation)
                .where(Conversation.owner_id == owner_id)
                .order_by(Conversation.created_at.desc(), Conversation.id)
            )
            return result.all()

    async def list_turns(
        self, conversation_id: uuid.UUID, owner_id: uuid.UUID, last: int | None = None
    ) -> Sequence[Turn]:
        async with self._database.transaction() as session:
            result = await session.scalars(
                select(Turn)
                .join(Conversation, Conversation.id == Turn.conversation_id)
                .where(Turn.conversation_id == conversation_id, Conversation.owner_id == owner_id)
                .order_by(Turn.ordinal.desc())
                .limit(last)
            )
            return result.all()[::-1]

    async def add_turn(self, turn: Turn, owner_id: uuid.UUID) -> bool:
        async with self._database.transaction() as session:
            # The row lock makes two answers that finish together take different numbers.
            conversation = await session.scalar(
                select(Conversation)
                .where(Conversation.id == turn.conversation_id, Conversation.owner_id == owner_id)
                .with_for_update()
            )
            if conversation is None:
                return False
            highest = await session.scalar(
                select(func.max(Turn.ordinal)).where(Turn.conversation_id == conversation.id)
            )
            turn.ordinal = 0 if highest is None else highest + 1
            if conversation.title is None:
                conversation.title = turn.question
            turn.citations = await self._without_deleted(session, turn.citations)
            session.add(turn)
            return True

    @staticmethod
    async def _without_deleted(
        session: AsyncSession, citations: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        cited = {uuid.UUID(citation["document_id"]) for citation in citations}
        # The lock makes a deletion wait until this turn is stored, and then it cleans the turn too.
        result = await session.scalars(
            select(Document.id)
            .where(Document.id.in_(cited))
            .order_by(Document.id)
            .with_for_update(read=True, key_share=True)
        )
        existing = {str(document_id) for document_id in result}
        return [c if c["document_id"] in existing else c | _WITHOUT_TEXT for c in citations]

    async def delete(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
        async with self._database.transaction() as session:
            deleted = await session.scalar(
                delete(Conversation)
                .where(Conversation.id == conversation_id, Conversation.owner_id == owner_id)
                .returning(Conversation.id)
            )
            return deleted is not None
