"""The HTTP layer is faked, so these run without a model or a network."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from docqa.config import HostedLLMSettings, SelfHostedLLMSettings, TunnelLLMSettings
from docqa.llm.base import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    LLMUnreachableError,
    Message,
)
from docqa.llm.providers import HostedLLM, SelfHostedLLM, TunnelLLM

URL = "https://llm/v1"
KEY = SecretStr("key")
QUESTION = [Message(role="user", content="How long is the warranty?")]

type Handler = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]


class Reply(BaseModel):
    text: str


def completion(content: str = '{"text": "ok"}', finish_reason: str = "stop") -> httpx.Response:
    body = {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}
    return httpx.Response(200, json=body)


def fake_http(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=URL, transport=httpx.MockTransport(handler))


def self_hosted(
    handler: Handler, reasoning_effort: str | None = None, temperature: float | None = None
) -> SelfHostedLLM:
    settings = SelfHostedLLMSettings(
        provider="self_hosted",
        base_url=URL,
        model="test-model",
        reasoning_effort=reasoning_effort,
        temperature=temperature,
    )
    return SelfHostedLLM(fake_http(handler), settings)


# --- Behaviour every provider inherits ---


async def test_sends_the_schema_and_parses_the_reply() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return completion('{"text": "24 months"}')

    assert await self_hosted(handler).generate(QUESTION, Reply) == Reply(text="24 months")
    assert seen[0].url == "https://llm/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body["model"] == "test-model"
    assert body["response_format"]["json_schema"]["schema"] == Reply.model_json_schema()
    assert "reasoning_effort" not in body
    assert "temperature" not in body


async def test_sends_optional_settings_when_set() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert (body["reasoning_effort"], body["temperature"]) == ("low", 0.0)
        return completion()

    await self_hosted(handler, reasoning_effort="low", temperature=0).generate(QUESTION, Reply)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ConnectError("refused"), LLMUnreachableError),
        (httpx.ConnectTimeout("slow"), LLMUnreachableError),
        (httpx.ReadTimeout("slow"), LLMTimeoutError),
        (httpx.ReadError("reset"), LLMUnavailableError),
    ],
)
async def test_transport_failures_are_translated(
    failure: Exception, expected: type[Exception]
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise failure

    llm = self_hosted(handler)
    with pytest.raises(LLMUnavailableError) as raised:
        await llm.generate(QUESTION, Reply)
    assert type(raised.value) is expected
    assert await llm.is_available() is False


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(httpx.Response(400), id="rejected-request"),
        pytest.param(httpx.Response(200, text="<html>"), id="not-json"),
        pytest.param(httpx.Response(200, json={"choices": []}), id="no-choices"),
        pytest.param(completion('{"wrong": 1}'), id="wrong-schema"),
        pytest.param(completion(finish_reason="length"), id="truncated"),
    ],
)
async def test_unusable_replies_are_rejected(response: httpx.Response) -> None:
    with pytest.raises(LLMResponseError):
        await self_hosted(lambda _: response).generate(QUESTION, Reply)


# --- HostedLLM: retries ---


class HostedHarness:
    """Answers with the given outcomes in order, and records the waits between attempts."""

    def __init__(self, *outcomes: httpx.Response | Exception) -> None:
        self.outcomes = list(outcomes)
        self.waits: list[float] = []
        settings = HostedLLMSettings(provider="hosted", base_url=URL, model="m", api_key=KEY)
        self.llm = HostedLLM(fake_http(self.handle), settings, sleep=self.sleep)

    def handle(self, _: httpx.Request) -> httpx.Response:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)


async def test_hosted_retries_with_growing_waits() -> None:
    harness = HostedHarness(httpx.Response(429), httpx.Response(503), completion())
    assert await harness.llm.generate(QUESTION, Reply) == Reply(text="ok")
    assert harness.waits == [0.5, 1.0]


async def test_hosted_gives_up_after_max_attempts() -> None:
    harness = HostedHarness(*[httpx.Response(503) for _ in range(4)])
    with pytest.raises(LLMUnavailableError):
        await harness.llm.generate(QUESTION, Reply)
    assert len(harness.outcomes) == 1


@pytest.mark.parametrize("outcome", [httpx.Response(401), httpx.ReadTimeout("slow")])
async def test_hosted_does_not_retry_what_will_not_help(
    outcome: httpx.Response | Exception,
) -> None:
    harness = HostedHarness(outcome, completion())
    with pytest.raises((LLMResponseError, LLMTimeoutError)):
        await harness.llm.generate(QUESTION, Reply)
    assert harness.waits == []


# --- TunnelLLM: cooldown and concurrency limit ---


def tunnel(handler: Handler, clock: Callable[[], float] = lambda: 0.0) -> TunnelLLM:
    settings = TunnelLLMSettings(
        provider="tunnel",
        base_url=URL,
        model="m",
        api_key=KEY,
        max_concurrency=2,
        cooldown_seconds=30,
    )
    return TunnelLLM(fake_http(handler), settings, clock=clock)


async def test_tunnel_stops_calling_a_pc_that_is_off_then_tries_again() -> None:
    now = 100.0
    pc_is_on = False
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if not pc_is_on:
            raise httpx.ConnectTimeout("off")
        return completion()

    llm = tunnel(handler, clock=lambda: now)
    for _ in range(3):
        with pytest.raises(LLMUnreachableError):
            await llm.generate(QUESTION, Reply)
    assert calls == 1

    pc_is_on = True
    now += 30
    assert await llm.generate(QUESTION, Reply) == Reply(text="ok")


async def test_tunnel_overload_does_not_start_the_cooldown() -> None:
    responses = [httpx.Response(503), completion()]
    llm = tunnel(lambda _: responses.pop(0))
    with pytest.raises(LLMUnavailableError):
        await llm.generate(QUESTION, Reply)
    assert await llm.generate(QUESTION, Reply) == Reply(text="ok")


async def test_tunnel_limits_concurrent_requests() -> None:
    active = 0
    peak = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return completion()

    llm = tunnel(handler)
    await asyncio.gather(*(llm.generate(QUESTION, Reply) for _ in range(6)))
    assert peak == 2
