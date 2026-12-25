"""A throwaway PostgreSQL per test run, using the same image as development."""

import subprocess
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
IMAGE = "docqa-database"


@pytest.fixture(scope="session")
def alembic_config() -> Iterator[Config]:
    # Takes about a second when nothing has changed.
    build = ["docker", "build", "--quiet", "--tag", IMAGE, str(BACKEND.parent / "database")]
    subprocess.run(build, check=True, capture_output=True)  # noqa: S603 - a fixed command.
    with PostgresContainer(IMAGE, driver="asyncpg") as postgres:
        config = Config(BACKEND / "alembic.ini")
        config.attributes["url"] = postgres.get_connection_url()
        command.upgrade(config, "head")
        yield config


@pytest.fixture
async def database(alembic_config: Config) -> AsyncIterator[Database]:
    db = Database(DatabaseSettings(url=SecretStr(alembic_config.attributes["url"])))
    yield db
    async with db.transaction() as session:
        await session.execute(text("TRUNCATE users CASCADE"))
    await db.aclose()
