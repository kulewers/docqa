"""Application factory. Run with: uv run uvicorn docqa.main:create_app --factory"""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response

from docqa.api import documents, health
from docqa.config import DatabaseSettings, Settings
from docqa.container import Container, open_container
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
    settings = Settings()
    database_settings = DatabaseSettings()
    configure_logging(settings.log_level, json=settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_container(settings, database_settings) as container:
            app.state.container = container
            log.info("startup", llm_provider=settings.llm.provider, llm_model=settings.llm.model)
            yield

    app = FastAPI(title="DocQA", lifespan=lifespan)
    _configure(app)
    return app


def _configure(app: FastAPI) -> None:
    app.middleware("http")(log_requests)
    app.include_router(health.router)
    app.include_router(documents.router)
