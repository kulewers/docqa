"""The background worker. Run with: celery -A docqa.worker worker

Celery on Windows cannot use its normal process pool, so run the worker in Docker there.
"""

import asyncio
import functools
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from celery import Task
from celery.exceptions import SoftTimeLimitExceeded
from celery.signals import worker_process_init, worker_process_shutdown
from opentelemetry import propagate
from opentelemetry.trace import SpanKind

from docqa.config import (
    ChunkingSettings,
    DatabaseSettings,
    EmbeddingSettings,
    LoggingSettings,
    QueueSettings,
    StorageSettings,
    TelemetrySettings,
)
from docqa.container import open_processor
from docqa.embeddings.onnx import OnnxEmbedder
from docqa.ingestion.jobs import PROCESS_DOCUMENT, create_celery
from docqa.ingestion.service import DocumentProcessor
from docqa.logging import configure_logging
from docqa.telemetry import span, start_telemetry

log = structlog.get_logger()

_logging = LoggingSettings()
configure_logging(_logging.level, json=_logging.as_json)
app = create_celery(QueueSettings())


@worker_process_init.connect
def _start_telemetry(**_: Any) -> None:
    """In each process that runs jobs, and not in the one that starts them."""
    stop = start_telemetry(TelemetrySettings(), "docqa-worker")
    worker_process_shutdown.connect(lambda **_: stop(), weak=False)


@functools.cache
def _embedder() -> OnnxEmbedder:
    """Loaded by the first job in each worker process, and then kept."""
    return OnnxEmbedder(EmbeddingSettings())


async def _with_processor(action: Callable[[DocumentProcessor], Awaitable[None]]) -> None:
    async with open_processor(
        DatabaseSettings(), StorageSettings(), ChunkingSettings(), _embedder()
    ) as processor:
        await action(processor)


@app.task(name=PROCESS_DOCUMENT, bind=True, max_retries=None)
def process_document(self: "Task[Any, Any]", document_id: str) -> None:
    parent = propagate.extract(self.request.headers or {})
    with span("process document", kind=SpanKind.CONSUMER, parent=parent):
        _process(self, document_id)


def _process(task: "Task[Any, Any]", document_id: str) -> None:
    key = uuid.UUID(document_id)
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(document_id=document_id)
    try:
        asyncio.run(_with_processor(lambda processor: processor.process(key)))
    except SoftTimeLimitExceeded:
        message = "The file took too long to process."
        asyncio.run(_with_processor(lambda processor: processor.fail(key, message)))
    except Exception as exc:
        # The processor counts attempts and gives up on a bad document. There is no limit here,
        # so that a long database outage does not lose jobs.
        log.exception("document_retry")
        countdown = min(5 * 2**task.request.retries, 300)
        raise task.retry(exc=exc, countdown=countdown) from exc
