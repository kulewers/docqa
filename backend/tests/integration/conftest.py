"""A throwaway PostgreSQL per test run, using the same image as development."""

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer

from docqa.config import DatabaseSettings
from docqa.db.database import Database

BACKEND = Path(__file__).parents[2]


@pytest.fixture(scope="session")
def alembic_config() -> Iterator[Config]:
    with PostgresContainer("pgvector/pgvector:pg17", driver="asyncpg") as postgres:
        config = Config(BACKEND / "alembic.ini")
        config.attributes["url"] = postgres.get_connection_url()
        command.upgrade(config, "head")
        yield config


@pytest.fixture
async def database(alembic_config: Config) -> AsyncIterator[Database]:
    db = Database(DatabaseSettings(url=SecretStr(alembic_config.attributes["url"])))
    yield db
    async with db.transaction() as session:
        await session.execute(text("TRUNCATE documents CASCADE"))
    await db.aclose()
