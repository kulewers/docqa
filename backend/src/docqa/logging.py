"""Structured logs: JSON lines in production, readable text in development.

Each entry is also handed to OpenTelemetry, which drops it unless `telemetry.py` was started.
"""

import logging
import sys
import time

import structlog
from opentelemetry import logs, trace
from opentelemetry.logs import SeverityNumber

_exporter = logs.get_logger("docqa")

_SEVERITY = {
    "debug": SeverityNumber.DEBUG,
    "info": SeverityNumber.INFO,
    "warning": SeverityNumber.WARN,
    "error": SeverityNumber.ERROR,
    "critical": SeverityNumber.FATAL,
}


def configure_logging(level: str, *, json: bool) -> None:
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    )
    processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        # Before the next ones, because OpenTelemetry has its own fields for the time and the trace.
        _export,
        _add_trace_id,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    if json:
        processors.append(structlog.processors.format_exc_info)
    structlog.configure(
        processors=[*processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level]),
    )


def _export(
    _: structlog.types.WrappedLogger, __: str, entry: structlog.types.EventDict
) -> structlog.types.EventDict:
    fields = {
        key: value if isinstance(value, bool | int | float) else str(value)
        for key, value in entry.items()
        if key not in ("event", "level", "exc_info") and value is not None
    }
    _emit(str(entry["event"]), entry["level"], fields, _exception(entry.get("exc_info")))
    return entry


def _exception(exc_info: object) -> BaseException | None:
    match exc_info:
        case BaseException():
            return exc_info
        case (_, BaseException() as error, _):
            return error
        case True:
            return sys.exc_info()[1]
        case _:
            return None


def _emit(
    message: str,
    level: str,
    fields: dict[str, bool | int | float | str],
    error: BaseException | None,
) -> None:
    _exporter.emit(
        timestamp=time.time_ns(),
        severity_number=_SEVERITY.get(level, SeverityNumber.INFO),
        severity_text=level,
        body=message,
        attributes=fields,
        exception=error,
    )


def _add_trace_id(
    _: structlog.types.WrappedLogger, __: str, entry: structlog.types.EventDict
) -> structlog.types.EventDict:
    current = trace.get_current_span().get_span_context()
    if current.is_valid:
        entry["trace_id"] = trace.format_trace_id(current.trace_id)
    return entry


class StandardLogExporter(logging.Handler):
    """Hands on what libraries write to Python's own logging, such as Celery."""

    def emit(self, record: logging.LogRecord) -> None:
        # A failed export is logged too. Sending that would only fail again.
        if record.name.startswith(("opentelemetry", "urllib3")):
            return
        try:
            error = record.exc_info[1] if record.exc_info else None
            _emit(record.getMessage(), record.levelname.lower(), {"logger": record.name}, error)
        except Exception:
            self.handleError(record)
