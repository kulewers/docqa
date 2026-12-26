"""Hands work to the background worker."""

import asyncio
import uuid
from abc import ABC, abstractmethod

from celery import Celery
from kombu.exceptions import OperationalError
from opentelemetry import propagate
from opentelemetry.trace import SpanKind

from docqa.config import QueueSettings
from docqa.telemetry import span

PROCESS_DOCUMENT = "docqa.process_document"


class QueueUnavailableError(Exception):
    pass


class JobQueue(ABC):
    @abstractmethod
    async def process_document(self, document_id: uuid.UUID) -> None:
        """Raises QueueUnavailableError if the job could not be queued."""


def create_celery(settings: QueueSettings) -> Celery:
    app = Celery("docqa", broker=settings.url.get_secret_value())
    app.conf.update(
        # Results live in PostgreSQL, so Celery does not need to store any.
        task_ignore_result=True,
        # Remove a job from the queue when it is done, not when it starts. If a worker dies,
        # another one gets the job, so processing must be safe to repeat.
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        # The soft limit lets us record a failure; the hard one kills a worker that is stuck.
        # Long, because a small server needs minutes to embed a very large document.
        task_soft_time_limit=15 * 60,
        task_time_limit=16 * 60,
        # Memory that a large PDF used is given back when the child process is replaced.
        worker_max_tasks_per_child=50,
        worker_redirect_stdouts=False,
        # Keep reconnecting for as long as Redis is away.
        broker_connection_retry_on_startup=True,
        broker_connection_max_retries=None,
        broker_transport_options={"socket_connect_timeout": 2, "socket_timeout": 5},
        task_publish_retry_policy={"max_retries": 1, "interval_start": 0, "interval_max": 0.2},
    )
    return app


class CeleryJobQueue(JobQueue):
    def __init__(self, app: Celery) -> None:
        self._app = app

    async def process_document(self, document_id: uuid.UUID) -> None:
        # Travels with the job, so that the worker continues the trace of the upload.
        headers: dict[str, str] = {}
        try:
            with span("queue job", kind=SpanKind.PRODUCER):
                propagate.inject(headers)
                await asyncio.to_thread(
                    self._app.send_task,
                    PROCESS_DOCUMENT,
                    args=[str(document_id)],
                    headers=headers,
                )
        except OperationalError as exc:
            raise QueueUnavailableError from exc
