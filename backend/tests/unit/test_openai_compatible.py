"""The HTTP layer is faked, so these run without a model or a network."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from docqa.llm.base import LLMResponseError, LLMUnavailableError, Message
from docqa.llm.openai_compatible import OpenAICompatibleClient

QUESTION = [Message(role="user", content="How long is the warranty?")]


class Reply(BaseModel):
    text: str


def make_client(
    handler: Callable[[httpx.Request], httpx.Response], reasoning_effort: str | None = None
) -> OpenAICompatibleClient:
    http = httpx.AsyncClient(base_url="http://llm/v1", transport=httpx.MockTransport(handler))
    return OpenAICompatibleClient(
        http, model="test-model", max_tokens=100, reasoning_effort=reasoning_effort
    )


def completion(content: str, finish_reason: str = "stop") -> dict[str, Any]:
    return {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}


async def test_sends_the_schema_and_parses_the_reply() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=completion('{"text": "24 months"}'))

    reply = await make_client(handler).generate(QUESTION, Reply)

    assert reply == Reply(text="24 months")
    assert seen[0].url == "http://llm/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body["model"] == "test-model"
    assert body["response_format"]["json_schema"]["schema"] == Reply.model_json_schema()
    assert "reasoning_effort" not in body


async def test_sends_reasoning_effort_when_set() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["reasoning_effort"] == "low"
        return httpx.Response(200, json=completion('{"text": "ok"}'))

    await make_client(handler, reasoning_effort="low").generate(QUESTION, Reply)


@pytest.mark.parametrize("status", [429, 503])
async def test_overload_is_unavailable(status: int) -> None:
    client = make_client(lambda _: httpx.Response(status))
    with pytest.raises(LLMUnavailableError):
        await client.generate(QUESTION, Reply)


async def test_connection_failure_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = make_client(handler)
    with pytest.raises(LLMUnavailableError):
        await client.generate(QUESTION, Reply)
    assert await client.is_available() is False


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(httpx.Response(400), id="rejected-request"),
        pytest.param(httpx.Response(200, text="<html>"), id="not-json"),
        pytest.param(httpx.Response(200, json={"choices": []}), id="no-choices"),
        pytest.param(httpx.Response(200, json=completion('{"wrong": 1}')), id="wrong-schema"),
        pytest.param(
            httpx.Response(200, json=completion('{"text": "cut"}', "length")), id="truncated"
        ),
    ],
)
async def test_unusable_replies_are_rejected(response: httpx.Response) -> None:
    client = make_client(lambda _: response)
    with pytest.raises(LLMResponseError):
        await client.generate(QUESTION, Reply)
