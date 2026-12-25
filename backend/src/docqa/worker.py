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

from docqa.config import (
    ChunkingSettings,
    DatabaseSettings,
    EmbeddingSettings,
    LoggingSettings,
    QueueSettings,
    StorageSettings,
)
from docqa.container import open_processor
from docqa.embeddings.onnx import OnnxEmbedder
from docqa.ingestion.jobs import PROCESS_DOCUMENT, create_celery
from docqa.ingestion.service import DocumentProcessor
from docqa.logging import configure_logging

log = structlog.get_logger()

_logging = LoggingSettings()
configure_logging(_logging.level, json=_logging.as_json)
app = create_celery(QueueSettings())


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
        countdown = min(5 * 2**self.request.retries, 300)
        raise self.retry(exc=exc, countdown=countdown) from exc
