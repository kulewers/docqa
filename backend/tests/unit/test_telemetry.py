import json
import logging
from contextlib import aclosing

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.trace import StatusCode, format_trace_id
from pydantic import ValidationError

from docqa.config import SelfHostedLLMSettings, TelemetrySettings
from docqa.ingestion.parsing import MARKDOWN
from docqa.llm.base import LLMTimeoutError, LLMUnavailableError
from docqa.llm.providers import SelfHostedLLM
from docqa.logging import StandardLogExporter, configure_logging
from docqa.main import build_app
from docqa.telemetry import start_telemetry
from tests.fakes import Fakes
from tests.recorder import Recorder
from tests.unit.test_conversations_api import HITS, ask, evidence, log_in, start
from tests.unit.test_ingestion import make_processor, queue_document
from tests.unit.test_llm_streaming import QUESTION, REPLY, Body, Head, event

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"


def make_llm(*chunks: bytes) -> SelfHostedLLM:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=Body(*chunks)))
    http = httpx.AsyncClient(transport=transport, base_url="https://llm/v1")
    settings = SelfHostedLLMSettings(provider="self_hosted", base_url="https://llm/v1", model="m")
    return SelfHostedLLM(http, settings)


# --- Requests ---


def test_a_request_continues_the_trace_and_hides_ids(recorder: Recorder) -> None:
    client = log_in(Fakes())
    url = start(client)
    recorder.clear()
    # The last two digits ask not to record the trace. A visitor must not be able to decide that.
    client.get(url, headers={"traceparent": f"00-{TRACE_ID}-b7ad6b7169203331-00"})

    route = "/api/conversations/{conversation_id}"
    span = recorder.spans()[f"GET {route}"]
    assert span.context is not None
    assert format_trace_id(span.context.trace_id) == TRACE_ID
    [(labels, seconds)] = recorder.points("http.server.request.duration")
    assert (labels["http.route"], labels["http.response.status_code"]) == (route, 200)
    assert seconds > 0


def test_unknown_paths_share_one_label(recorder: Recorder) -> None:
    client = TestClient(build_app(Fakes().container))
    for path in ("/wp-admin", "/.env"):
        assert client.get(path).status_code == 404
    [(labels, _)] = recorder.points("http.server.request.duration")
    assert "http.route" not in labels


def test_health_checks_are_not_recorded(recorder: Recorder) -> None:
    client = TestClient(build_app(Fakes().container))
    client.get("/healthz")
    client.get("/readyz")
    assert recorder.spans() == {}
    assert recorder.points("http.server.request.duration") == []


def test_an_unexpected_error_is_a_failed_request(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes()
    client = log_in(fakes)

    async def broken(*_: object) -> None:
        raise RuntimeError("secret text of a document")

    monkeypatch.setattr(fakes.conversations, "list_all", broken)
    recorder.clear()
    with pytest.raises(RuntimeError):
        client.get("/api/conversations")
    span = recorder.spans()["GET /api/conversations"]
    assert span.status.status_code is StatusCode.ERROR
    assert "secret" not in span.to_json()
    [(labels, _)] = recorder.points("http.server.request.duration")
    assert labels["error.type"] == "RuntimeError"
    # The log has the details, and leads to the trace.
    [record] = [r for r in recorder.logs() if r.log_record.severity_text == "ERROR"]
    assert "Traceback" in str((record.log_record.attributes or {})["exception.stacktrace"])
    assert span.context is not None
    assert record.log_record.trace_id == span.context.trace_id


# --- Questions ---


@pytest.mark.parametrize(
    ("stream", "outcome"),
    [
        ([evidence(1), "It weighs 14 kg."], "answered"),
        ([evidence(answerable=False)], "not_found"),
        ([LLMUnavailableError("down")], "failed"),
        ([evidence(1), "It", LLMTimeoutError("slow")], "failed"),
    ],
)
def test_questions_are_counted_by_outcome(
    recorder: Recorder, stream: list[object], outcome: str
) -> None:
    fakes = Fakes()
    fakes.retriever.hits = HITS
    fakes.llm.streams = [stream]  # type: ignore[list-item]
    client = log_in(fakes)
    ask(client, start(client))
    [(labels, _)] = recorder.points("docqa.question.duration")
    assert labels == {"outcome": outcome}


def test_the_question_and_the_answer_are_not_recorded(recorder: Recorder) -> None:
    configure_logging("DEBUG", json=True)
    fakes = Fakes()
    fakes.retriever.hits = HITS
    fakes.llm.streams = [[evidence(1), "It weighs 14 kg."]]
    client = log_in(fakes)
    ask(client, start(client), "How heavy is it?")
    records = recorder.logs()
    assert {"question_answered", "request"} <= {str(record.log_record.body) for record in records}
    everything = " ".join(
        [span.to_json() for span in recorder.spans().values()]
        + [record.to_json() for record in records]
    )
    for text in ("heavy", "weighs", "manual.pdf", "anna@example.com"):
        assert text not in everything


# --- The language model ---


async def test_a_streamed_reply_counts_its_tokens(recorder: Recorder) -> None:
    usage = {"choices": [], "usage": {"prompt_tokens": 90, "completion_tokens": 7}}
    last = b"data: " + json.dumps(usage).encode() + b"\n\n"
    llm = make_llm(event(REPLY), event(None, "stop"), last)
    async with aclosing(llm.stream(QUESTION, Head)) as reply:
        assert len([part async for part in reply]) == 2
    counts = {labels["type"]: count for labels, count in recorder.points("docqa.llm.tokens")}
    assert counts == {"input": 90, "output": 7}
    attributes = recorder.spans()["llm Head"].attributes or {}
    assert (attributes["outcome"], attributes["gen_ai.usage.output_tokens"]) == ("ok", 7)


async def test_closing_a_stream_early_is_not_a_failure(recorder: Recorder) -> None:
    llm = make_llm(event(REPLY[:-5]), event(REPLY[-5:]), event(None, "stop"))
    async with aclosing(llm.stream(QUESTION, Head)) as reply:
        await anext(reply)
    span = recorder.spans()["llm Head"]
    assert (span.attributes or {})["outcome"] == "stopped"
    assert span.status.status_code is StatusCode.UNSET


async def test_strange_token_counts_do_no_harm(recorder: Recorder) -> None:
    usage = b'data: {"choices": [], "usage": {"prompt_tokens": "many"}}\n\n'
    llm = make_llm(event(REPLY), event(None, "stop"), usage)
    async with aclosing(llm.stream(QUESTION, Head)) as reply:
        assert len([part async for part in reply]) == 2
    assert recorder.points("docqa.llm.tokens") == []


# --- Documents ---


@pytest.mark.parametrize(("content", "outcome"), [(b"# Pump\nBlue.", "ready"), (b" ", "failed")])
async def test_documents_are_counted_by_outcome(
    recorder: Recorder, content: bytes, outcome: str
) -> None:
    fakes = Fakes()
    document = await queue_document(fakes, content, MARKDOWN)
    await make_processor(fakes).process(document.id)
    [(labels, _)] = recorder.points("docqa.document.duration")
    assert labels == {"outcome": outcome}


# --- Logs ---


def test_library_errors_are_sent_with_their_stack_trace(recorder: Recorder) -> None:
    logger = logging.Logger("celery.worker")
    logger.addHandler(StandardLogExporter())
    try:
        raise RuntimeError("broken")
    except RuntimeError:
        logger.exception("Exception in %s", "a job")
    [record] = recorder.logs()
    attributes = record.log_record.attributes or {}
    assert record.log_record.body == "Exception in a job"
    assert attributes["exception.type"] == "RuntimeError"
    assert "test_telemetry.py" in str(attributes["exception.stacktrace"])


def test_failed_exports_are_not_sent_again(recorder: Recorder) -> None:
    logger = logging.Logger("opentelemetry.exporter")
    logger.addHandler(StandardLogExporter())
    logger.error("Loki is down")
    assert recorder.logs() == ()


# --- Settings ---


def test_nothing_is_sent_without_an_address(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        pytest.fail("This would send data")

    for name in ("OTLPSpanExporter", "OTLPMetricExporter", "OTLPLogExporter"):
        monkeypatch.setattr(f"docqa.telemetry.{name}", fail)
    start_telemetry(TelemetrySettings(_env_file=None), "test")()


def test_an_address_needs_a_scheme() -> None:
    with pytest.raises(ValidationError):
        TelemetrySettings(_env_file=None, logs_url="loki:3100")
