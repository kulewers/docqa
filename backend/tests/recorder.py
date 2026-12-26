"""Keeps metrics, logs and traces in memory, instead of sending them."""

import functools
from collections.abc import Sequence

import pytest
from opentelemetry import logs, metrics, trace
from opentelemetry.sdk.logs import LoggerProvider, ReadableLogRecord
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    HistogramDataPoint,
    InMemoryMetricReader,
    NumberDataPoint,
)
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from docqa.telemetry import SAMPLER


class Recorder:
    def __init__(self) -> None:
        self._spans = InMemorySpanExporter()
        self._logs = InMemoryLogRecordExporter()
        # "Delta" means that each reading starts at zero again.
        delta = AggregationTemporality.DELTA
        self._reader = InMemoryMetricReader({Counter: delta, Histogram: delta})

        tracer_provider = TracerProvider(sampler=SAMPLER)
        tracer_provider.add_span_processor(SimpleSpanProcessor(self._spans))
        trace.set_tracer_provider(tracer_provider)
        metrics.set_meter_provider(MeterProvider([self._reader]))
        logger_provider = LoggerProvider()
        logger_provider.add_log_record_processor(SimpleLogRecordProcessor(self._logs))
        logs.set_logger_provider(logger_provider)

    def clear(self) -> None:
        self._spans.clear()
        self._logs.clear()
        self._reader.get_metrics_data()

    def spans(self) -> dict[str, ReadableSpan]:
        """By name. Of several with the same name, the last one."""
        return {span.name: span for span in self._spans.get_finished_spans()}

    def logs(self) -> Sequence[ReadableLogRecord]:
        return self._logs.get_finished_logs()

    def points(self, name: str) -> list[tuple[dict[str, object], float]]:
        """The labels of each series since the last reading, with its sum."""
        data = self._reader.get_metrics_data()
        found: list[tuple[dict[str, object], float]] = []
        for resource in data.resource_metrics if data else []:
            for scope in resource.scope_metrics:
                for metric in scope.metrics:
                    for point in metric.data.data_points if metric.name == name else []:
                        assert isinstance(point, HistogramDataPoint | NumberDataPoint)
                        total = point.sum if isinstance(point, HistogramDataPoint) else point.value
                        found.append((dict(point.attributes or {}), total))
        return found


@functools.cache
def _recorder() -> Recorder:
    # OpenTelemetry accepts only one provider for each process.
    return Recorder()


@pytest.fixture
def recorder() -> Recorder:
    _recorder().clear()
    return _recorder()
