"""Gives every request an ID and a log entry. FastAPI itself measures and traces the requests.

This is plain ASGI and not `@app.middleware`, because that one is finished when the reply starts. An
answer is streamed for seconds after that.
"""

import time
import uuid
from collections.abc import MutableMapping
from typing import Any

import structlog
from fastapi.telemetry import TelemetryConfig
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

log = structlog.get_logger()


def is_health_check(scope: MutableMapping[str, Any]) -> bool:
    """Docker asks for these every few seconds, which would bury everything else."""
    return scope.get("path") in ("/healthz", "/readyz")


FASTAPI_TELEMETRY = TelemetryConfig(
    exclude=is_health_check,
    # A span for each internal phase of FastAPI. Our own spans say more.
    operation_spans=False,
)


class RequestLog:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        status = 500
        first_byte_ms: float | None = None
        complete = False

        def elapsed_ms() -> float:
            return round((time.perf_counter() - start) * 1000, 1)

        async def observed_send(message: Message) -> None:
            nonlocal status, first_byte_ms, complete
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            elif message["type"] == "http.response.body":
                if first_byte_ms is None:
                    first_byte_ms = elapsed_ms()
                complete = not message.get("more_body", False)
            await send(message)

        try:
            await self._app(scope, receive, observed_send)
        finally:
            write = log.debug if is_health_check(scope) and status < 400 else log.info
            write(
                "request",
                method=scope["method"],
                path=scope["path"],
                status=status,
                first_byte_ms=first_byte_ms,
                duration_ms=elapsed_ms(),
                complete=complete,
            )
