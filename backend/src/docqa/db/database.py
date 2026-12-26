from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import SpanKind
from sqlalchemy import Connection, Engine, event, text
from sqlalchemy.engine import ExceptionContext
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from docqa.config import DatabaseSettings
from docqa.telemetry import mark_failed, tracer

# Inserting many rows makes one very long statement.
_MAX_QUERY_CHARS = 1000


class Database:
    """Owns the connection pool."""

    def __init__(self, settings: DatabaseSettings) -> None:
        self._engine = create_async_engine(
            settings.url.get_secret_value(),
            pool_size=settings.pool_size,
            # Replaces connections that died while idle, for example after a database restart.
            pool_pre_ping=True,
            connect_args={"timeout": 5},
            # Error messages end up in the logs, and the values are text from documents.
            hide_parameters=True,
        )
        _trace_queries(self._engine.sync_engine)
        self._sessions = async_sessionmaker(self._engine, expire_on_commit=False)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncSession]:
        """Commit when the block succeeds, roll back when it raises."""
        async with self._sessions.begin() as session:
            yield session

    async def is_available(self) -> bool:
        try:
            async with self._engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
        except (SQLAlchemyError, OSError):
            return False
        return True

    async def aclose(self) -> None:
        await self._engine.dispose()


def _trace_queries(engine: Engine) -> None:
    """Add every query to the trace of the request or job that runs it, without its values."""

    @event.listens_for(engine, "before_cursor_execute")
    def start(connection: Connection, _cursor: Any, statement: str, *_: Any) -> None:
        # Without a parent, every health check would become a trace of its own.
        if trace.get_current_span().get_span_context().is_valid:
            statement = " ".join(statement.split())
            connection.info["span"] = tracer.start_span(
                f"db {statement.partition(' ')[0]}",
                kind=SpanKind.CLIENT,
                attributes={
                    "db.system.name": "postgresql",
                    "db.query.text": statement[:_MAX_QUERY_CHARS],
                },
            )

    @event.listens_for(engine, "after_cursor_execute")
    def finish(connection: Connection, *_: Any) -> None:
        if span := connection.info.pop("span", None):
            span.end()

    @event.listens_for(engine, "handle_error")
    def fail(context: ExceptionContext) -> None:
        if context.connection and (span := context.connection.info.pop("span", None)):
            if isinstance(context.original_exception, Exception):
                mark_failed(span, context.original_exception)
            span.end()
