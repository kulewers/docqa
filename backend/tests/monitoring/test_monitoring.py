"""Follows one upload and one question through the running monitoring stack.

Everything is read through Grafana, so this also checks the connections to its data sources.
"""

import json
import os
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.stack_client import new_user, upload_and_wait

pytestmark = pytest.mark.monitoring

GRAFANA_URL = os.environ.get("DOCQA_GRAFANA_URL", "http://127.0.0.1:3000")
# Only the production stack asks for one.
PASSWORD = os.environ.get("DOCQA_GRAFANA_PASSWORD")
DASHBOARD = Path(__file__).parents[3] / "deploy/monitoring/grafana/dashboards/docqa.json"
QUESTION = "How heavy is the X200 pump?"


@pytest.fixture(scope="module")
def grafana() -> Iterator[httpx.Client]:
    auth = ("admin", PASSWORD) if PASSWORD else None
    with httpx.Client(base_url=GRAFANA_URL, auth=auth, timeout=30) as client:
        yield client


@pytest.fixture(scope="module")
def requests() -> dict[str, str]:
    """The request IDs of an upload and a question."""
    with new_user() as client:
        text = b"# Pump\n\nThe X200 pump weighs 14 kg."
        assert upload_and_wait(client, "pump.md", text)["status"] == "ready"
        upload = client.post("/api/documents", files={"file": ("b.md", b"# Fan\n\nIt is red.")})
        url = f"/api/conversations/{client.post('/api/conversations').json()['id']}/questions"
        question = client.post(url, json={"question": QUESTION})
        assert "event: done" in question.text
    return {"upload": upload.headers["x-request-id"], "question": question.headers["x-request-id"]}


def wait_for[T](find: Callable[[], T | None]) -> T:
    """Metrics are sent every 15 seconds, and the rest every few seconds."""
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if found := find():
            return found
        time.sleep(1)
    pytest.fail("Nothing arrived within 45 seconds")


def source(grafana: httpx.Client, name: str, path: str, **params: str) -> Any:
    response = grafana.get(f"/api/datasources/proxy/uid/{name}/{path}", params=params)
    if response.status_code == 404:  # A trace that has not arrived yet.
        return {}
    response.raise_for_status()
    return response.json()


def find_trace(grafana: httpx.Client, request_id: str, spans: set[str]) -> str:
    """From the request ID to the log, and from there to a trace that has all of these spans."""
    query = f'{{service_name="docqa-api"}} | request_id="{request_id}" |= "request"'

    def logged() -> str | None:
        found = source(grafana, "loki", "loki/api/v1/query_range", query=query)["data"]["result"]
        return found[0]["stream"]["trace_id"] if found else None

    trace_id = wait_for(logged)

    def traced() -> str | None:
        trace = json.dumps(source(grafana, "tempo", f"api/v2/traces/{trace_id}"))
        return trace if all(f'"name": "{span}"' in trace for span in spans) else None

    return wait_for(traced)


def test_the_trace_of_an_upload_continues_in_the_worker(
    grafana: httpx.Client, requests: dict[str, str]
) -> None:
    spans = {"POST /api/documents", "queue job", "process document", "parse", "embed", "db INSERT"}
    trace = find_trace(grafana, requests["upload"], spans)
    assert "docqa-api" in trace
    assert "docqa-worker" in trace


def test_the_trace_of_a_question_shows_the_model_but_not_the_text(
    grafana: httpx.Client, requests: dict[str, str]
) -> None:
    trace = find_trace(grafana, requests["question"], {"search", "embed", "llm Evidence"})
    assert "gen_ai.usage.input_tokens" in trace
    for text in (QUESTION, "14 kg", "pump.md", "@example.com"):
        assert text not in trace


def test_every_chart_has_a_working_query(grafana: httpx.Client, requests: dict[str, str]) -> None:
    assert grafana.get("/api/dashboards/uid/docqa").status_code == 200
    queries = {
        target["expr"]: panel["title"]
        for panel in json.loads(DASHBOARD.read_text(encoding="utf-8"))["panels"]
        for target in panel.get("targets", [])
        if target["datasource"]["type"] == "prometheus"
    }
    # A wrong metric name would only give an empty chart.
    metric = re.compile(r"\w+_(?:bucket|count|total)\b")
    used = {name for query in queries for name in metric.findall(query)}
    assert len(used) > 5
    wait_for(lambda: used <= set(query_prometheus(grafana, "label/__name__/values")))

    for query, title in queries.items():
        for variable in ("$__range", "$__interval", "$__rate_interval"):
            query = query.replace(variable, "5m")
        assert "result" in query_prometheus(grafana, "query", query=query), title

    asked = "sum(increase(docqa_question_duration_seconds_count[5m]))"
    [total] = query_prometheus(grafana, "query", query=asked)["result"]
    assert float(total["value"][1]) > 0


def query_prometheus(grafana: httpx.Client, path: str, **params: str) -> Any:
    return source(grafana, "prometheus", f"api/v1/{path}", **params)["data"]
