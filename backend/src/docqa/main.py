"""Application factory. Run with: uv run uvicorn docqa.main:create_app --factory"""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
import structlog
from fastapi import FastAPI, Request, Response

from docqa.api import health
from docqa.config import Settings
from docqa.llm.base import LLMClient
from docqa.llm.openai_compatible import OpenAICompatibleClient
from docqa.logging import configure_logging

log = structlog.get_logger()


def build_http_client(settings: Settings) -> httpx.AsyncClient:
    headers = {}
    if settings.llm_api_key is not None:
        headers["Authorization"] = f"Bearer {settings.llm_api_key.get_secret_value()}"
    return httpx.AsyncClient(
        base_url=settings.llm_base_url,
        headers=headers,
        timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=5.0),
    )


def build_llm(settings: Settings, http: httpx.AsyncClient) -> LLMClient:
    return OpenAICompatibleClient(
        http,
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_reasoning_effort,
    )


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    """Build the app. Tests pass their own `llm`; production builds the real one."""
    settings = settings or Settings()
    configure_logging(settings.log_level, json=settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with build_http_client(settings) as http:
            app.state.llm = llm or build_llm(settings, http)
            log.info("startup", llm_model=settings.llm_model)
            yield

    app = FastAPI(title="DocQA", lifespan=lifespan)

    @app.middleware("http")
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

    app.include_router(health.router)
    return app
