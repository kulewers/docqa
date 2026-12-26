"""Application factory. Run with: uv run uvicorn docqa.main:create_app --factory"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from docqa.api import auth, conversations, documents, health, search
from docqa.api.errors import handle_llm_error
from docqa.api.limits import BodySizeLimit
from docqa.api.observer import FASTAPI_TELEMETRY, RequestLog
from docqa.config import (
    AnsweringSettings,
    AuthSettings,
    DatabaseSettings,
    EmbeddingSettings,
    LoggingSettings,
    QueueSettings,
    Settings,
    StorageSettings,
    TelemetrySettings,
)
from docqa.container import Container, open_container
from docqa.llm.base import LLMError
from docqa.logging import configure_logging
from docqa.telemetry import start_telemetry

log = structlog.get_logger()


def build_app(container: Container, max_upload_bytes: int = 1024 * 1024) -> FastAPI:
    """Routes and middleware around ready-made dependencies. Tests call this with fakes."""

    app = FastAPI(title="DocQA", telemetry=FASTAPI_TELEMETRY)
    app.state.container = container
    _configure(app, max_upload_bytes)
    return app


def create_app() -> FastAPI:
    """The real application: reads the environment and connects to real services."""
    logging_settings = LoggingSettings()
    configure_logging(logging_settings.level, json=logging_settings.as_json)
    settings = Settings()
    # Read here and not in lifespan, so that a missing variable stops the process at once.
    database, storage = DatabaseSettings(), StorageSettings()
    queue, auth_settings, embedding = QueueSettings(), AuthSettings(), EmbeddingSettings()
    answering, telemetry = AnsweringSettings(), TelemetrySettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        stop_telemetry = start_telemetry(telemetry, "docqa-api")
        try:
            async with open_container(
                settings, database, storage, queue, auth_settings, embedding, answering
            ) as container:
                app.state.container = container
                log.info(
                    "startup", llm_provider=settings.llm.provider, llm_model=settings.llm.model
                )
                yield
        finally:
            await asyncio.to_thread(stop_telemetry)

    app = FastAPI(title="DocQA", lifespan=lifespan, telemetry=FASTAPI_TELEMETRY)
    _configure(app, storage.max_upload_bytes)
    return app


def _configure(app: FastAPI, max_upload_bytes: int) -> None:
    app.add_middleware(BodySizeLimit, max_upload_bytes=max_upload_bytes)
    # Added last, so it comes first and also logs what the limit refuses.
    app.add_middleware(RequestLog)
    app.add_exception_handler(LLMError, handle_llm_error)
    app.include_router(health.router)
    app.include_router(auth.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(search.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
