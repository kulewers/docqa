from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from docqa.config import DatabaseSettings


class Database:
    """Owns the connection pool."""

    def __init__(self, settings: DatabaseSettings) -> None:
        self._engine = create_async_engine(
            settings.url.get_secret_value(),
            pool_size=settings.pool_size,
            # Replaces connections that died while idle, for example after a database restart.
            pool_pre_ping=True,
            connect_args={"timeout": 5},
        )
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
