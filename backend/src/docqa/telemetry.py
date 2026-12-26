"""Sends metrics, logs and traces to the monitoring stack, over OpenTelemetry's protocol (OTLP).

The rest of the code can always measure and open spans. Until `start_telemetry` is called with an
address, that does nothing.

Traces and metrics contain names, counts, durations and SQL without its values. Questions, answers,
file names and document text are left out, and so are error messages, because those can quote them.
Only the logs have those, for unexpected errors.
"""

import logging
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from opentelemetry import context as otel_context
from opentelemetry import logs, metrics, trace
from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.logs import LoggerProvider, LogRecordLimits
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import SERVICE_INSTANCE_ID, SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from docqa.config import TelemetrySettings
from docqa.logging import StandardLogExporter

# Short, so that a monitoring stack that is down does not hold up a shutdown.
_TIMEOUT_SECONDS = 3
# Loki refuses a log record above 64 KB, and a stack trace can be long.
_MAX_LOG_VALUE_CHARS = 16_000

# The default would let a visitor switch off tracing with a request header.
SAMPLER = ALWAYS_ON

tracer = trace.get_tracer("docqa")
_meter = metrics.get_meter("docqa")

# From a fast database query up to a slow answer.
_SECONDS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 30, 60, 120]


def _duration(name: str, description: str) -> metrics.Histogram:
    return _meter.create_histogram(
        name, unit="s", description=description, explicit_bucket_boundaries_advisory=_SECONDS
    )


# FastAPI adds `http.server.request.duration`.
llm_duration = _duration("gen_ai.client.operation.duration", "One call to the language model")
llm_tokens = _meter.create_counter(
    "docqa.llm.tokens", unit="{token}", description="Tokens read and written by the language model"
)
question_duration = _duration("docqa.question.duration", "Until the answer is complete")
question_wait = _duration("docqa.question.wait", "Until the answer starts to appear")
document_duration = _duration("docqa.document.duration", "One attempt to process a document")
dropped_citations = _meter.create_counter(
    "docqa.citations.dropped", description="Citations whose quote is not in the passage"
)


@contextmanager
def span(
    name: str,
    *,
    kind: SpanKind = SpanKind.INTERNAL,
    parent: otel_context.Context | None = None,
    **attributes: AttributeValue,
) -> Iterator[Span]:
    """A timed part of a trace. Spans that are opened inside it become its children.

    Do not hold it open across a `yield` of an async generator: the code that reads the generator
    may run in another context. Use `tracer.start_span` there.
    """
    with tracer.start_as_current_span(
        name,
        context=parent,
        kind=kind,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except Exception as exc:
            mark_failed(current, exc)
            raise


def mark_failed(failed: Span, error: Exception) -> None:
    failed.set_status(Status(StatusCode.ERROR, type(error).__name__))


def start_telemetry(settings: TelemetrySettings, service: str) -> Callable[[], None]:
    """Start sending, and return a function that sends what is left and stops.

    Call it once in each process, and in a process pool only after the fork: the sending threads do
    not survive one, and every process needs its own instance ID to keep its counters apart.
    """
    resource = Resource.create({SERVICE_NAME: service, SERVICE_INSTANCE_ID: uuid.uuid4().hex})
    stop: list[Callable[[], None]] = []

    if settings.traces_url:
        tracer_provider = TracerProvider(resource=resource, sampler=SAMPLER)
        tracer_provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(settings.traces_url, timeout=_TIMEOUT_SECONDS))
        )
        trace.set_tracer_provider(tracer_provider)
        stop.append(tracer_provider.shutdown)

    if settings.metrics_url:
        reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(settings.metrics_url, timeout=_TIMEOUT_SECONDS),
            export_interval_millis=settings.metrics_interval_seconds * 1000,
        )
        meter_provider = MeterProvider([reader], resource=resource)
        metrics.set_meter_provider(meter_provider)
        stop.append(meter_provider.shutdown)

    if settings.logs_url:
        limits = LogRecordLimits(max_attribute_length=_MAX_LOG_VALUE_CHARS)
        logger_provider = LoggerProvider(resource=resource, log_record_limits=limits)
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(OTLPLogExporter(settings.logs_url, timeout=_TIMEOUT_SECONDS))
        )
        logs.set_logger_provider(logger_provider)
        # Python prints warnings of libraries only while there is no other handler, so first add one
        # that prints them. It also reports when sending fails.
        logging.basicConfig(level=logging.WARNING)
        logging.getLogger().addHandler(StandardLogExporter(logging.WARNING))
        stop.append(logger_provider.shutdown)

    def stop_all() -> None:
        for function in stop:
            function()

    return stop_all
