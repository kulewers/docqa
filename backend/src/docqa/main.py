"""Application factory. Run with: uv run uvicorn docqa.main:create_app --factory"""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response

from docqa.api import auth, conversations, documents, health, search
from docqa.api.errors import handle_llm_error
from docqa.config import (
    AnsweringSettings,
    AuthSettings,
    DatabaseSettings,
    EmbeddingSettings,
    LoggingSettings,
    QueueSettings,
    Settings,
    StorageSettings,
)
from docqa.container import Container, open_container
from docqa.llm.base import LLMError
from docqa.logging import configure_logging

log = structlog.get_logger()


async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    request_id = uuid.uuid4().hex
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        log.info(
            "request",
            method=request.method,
            path=request.url.path,
            status=status,
            duration_ms=round((time.perf_counter() - start) * 1000, 1),
        )


def build_app(container: Container) -> FastAPI:
    """Routes and middleware around ready-made dependencies. Tests call this with fakes."""

    app = FastAPI(title="DocQA")
    app.state.container = container
    _configure(app)
    return app


def create_app() -> FastAPI:
    """The real application: reads the environment and connects to real services."""
    logging_settings = LoggingSettings()
    configure_logging(logging_settings.level, json=logging_settings.as_json)
    settings = Settings()
    # Read here and not in lifespan, so that a missing variable stops the process at once.
    database, storage = DatabaseSettings(), StorageSettings()
    queue, auth_settings, embedding = QueueSettings(), AuthSettings(), EmbeddingSettings()
    answering = AnsweringSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_container(
            settings, database, storage, queue, auth_settings, embedding, answering
        ) as container:
            app.state.container = container
            log.info("startup", llm_provider=settings.llm.provider, llm_model=settings.llm.model)
            yield

    app = FastAPI(title="DocQA", lifespan=lifespan)
    _configure(app)
    return app


def _configure(app: FastAPI) -> None:
    app.middleware("http")(log_requests)
    app.add_exception_handler(LLMError, handle_llm_error)
    app.include_router(health.router)
    app.include_router(auth.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(search.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
