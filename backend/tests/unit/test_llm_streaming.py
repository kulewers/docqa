"""Streaming through the real client, with only the HTTP layer faked."""

import json
from collections.abc import AsyncIterator
from contextlib import aclosing

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from docqa.config import HostedLLMSettings, SelfHostedLLMSettings, TunnelLLMSettings
from docqa.llm.base import (
    LLMClient,
    LLMError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    LLMUnreachableError,
    Message,
)
from docqa.llm.providers import HostedLLM, SelfHostedLLM, TunnelLLM
from docqa.llm.streaming import StreamedReply

URL = "https://llm/v1"
QUESTION = [Message(role="user", content="How heavy is it?")]


class Head(BaseModel):
    ok: bool
    numbers: list[int]


HEAD = Head(ok=True, numbers=[1, 12])
TEXT = 'It weighs "14 kg".\nThat is \U0001f600 \u2028 heavy \\ caf\u00e9'
REPLY = json.dumps({"ok": True, "numbers": [1, 12], "text": TEXT})


def event(content: str | None = None, finish_reason: str | None = None) -> bytes:
    delta = {} if content is None else {"content": content}
    body = {"choices": [{"delta": delta, "finish_reason": finish_reason}]}
    return b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n"


def events(content: str, finish_reason: str | None = "stop") -> bytes:
    pieces = [content[i : i + 3] for i in range(0, len(content), 3)]
    return b"".join([event(), *map(event, pieces), event(None, finish_reason), b"data: [DONE]\n\n"])


class Body(httpx.AsyncByteStream):
    """Sends its chunks one by one, and remembers whether it was closed."""

    def __init__(self, *chunks: bytes | Exception) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def fake_http(*outcomes: httpx.Response | Exception) -> httpx.AsyncClient:
    remaining = list(outcomes)

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return httpx.AsyncClient(base_url=URL, transport=httpx.MockTransport(handler))


def self_hosted(body: Body) -> SelfHostedLLM:
    settings = SelfHostedLLMSettings(provider="self_hosted", base_url=URL, model="m")
    return SelfHostedLLM(fake_http(httpx.Response(200, stream=body)), settings)


async def read(llm: LLMClient) -> tuple[list[Head | str], LLMError | None]:
    """Everything that was released, and the error that ended it."""
    parts: list[Head | str] = []
    try:
        async for part in llm.stream(QUESTION, Head):
            parts.append(part)
    except LLMError as exc:
        return parts, exc
    return parts, None


# --- The reply itself ---


def test_the_schema_asks_for_the_head_before_the_text() -> None:
    schema = StreamedReply(Head).output.model_json_schema()
    assert list(schema["properties"]) == ["ok", "numbers", "text"]
    assert schema["required"] == ["ok", "numbers", "text"]


@pytest.mark.parametrize("ascii_only", [True, False])
def test_a_reply_may_be_split_anywhere(ascii_only: bool) -> None:
    content = json.dumps(HEAD.model_dump() | {"text": TEXT}, ensure_ascii=ascii_only)
    for cut in range(len(content) + 1):
        reply = StreamedReply(Head)
        parts = [*reply.feed(content[:cut]), *reply.feed(content[cut:]), *reply.finish("stop")]
        assert parts[0] == HEAD
        assert "".join(str(part) for part in parts[1:]) == TEXT


def test_text_is_released_while_it_is_written() -> None:
    reply = StreamedReply(Head)
    assert list(reply.feed('{"ok": true, "numbers": [1')) == []
    # The list is closed, but only the next field proves that nothing else belongs to it.
    assert list(reply.feed("2]")) == []
    assert list(reply.feed(', "text": "It wei')) == [Head(ok=True, numbers=[12]), "It wei"]
    assert list(reply.feed("ghs")) == ["ghs"]


def test_text_that_comes_too_early_is_held_back() -> None:
    reply = StreamedReply(Head)
    assert list(reply.feed('{"text": "Hello", "ok": true, "numbers": [1')) == []
    assert list(reply.feed("]}")) == []
    assert list(reply.finish("stop")) == [Head(ok=True, numbers=[1]), "Hello"]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("I think it is heavy", id="not-json"),
        pytest.param("[1, 2]", id="not-an-object"),
        pytest.param("", id="empty"),
        pytest.param('{"ok": "maybe", "numbers": [1], "text": "x"}', id="wrong-type"),
        pytest.param('{"ok": true, "text": "x"}', id="missing-field"),
        pytest.param('{"ok": true, "numbers": [1]}', id="missing-text"),
        pytest.param('{"ok": true, "numbers": [1], "text": 5}', id="text-is-a-number"),
        pytest.param('{"ok": true, "numbers": [1], "text": "x", "ok": false}', id="changed-head"),
        pytest.param('{"ok": true, "numbers": [1], "text": "x", "text": "y"}', id="changed-text"),
        pytest.param('{"ok": true, "numbers": [1], "text": "x"', id="never-closed"),
    ],
)
async def test_unusable_replies_are_rejected(content: str) -> None:
    _, error = await read(self_hosted(Body(events(content))))
    assert type(error) is LLMResponseError


# --- The stream around it ---


async def test_network_chunks_may_be_split_anywhere() -> None:
    data = events(REPLY)
    parts, error = await read(self_hosted(Body(*(data[i : i + 7] for i in range(0, len(data), 7)))))
    assert error is None
    assert parts[0] == HEAD
    assert "".join(str(part) for part in parts[1:]) == TEXT
    assert len(parts) > 5


async def test_other_events_are_ignored() -> None:
    usage = b'data: {"choices": [], "usage": {"total_tokens": 9}}\r\n\r\n'
    thinking = b'data: {"choices": [{"delta": {"reasoning_content": "hm", "content": null}}]}\n\n'
    body = Body(b": ping\n\n", thinking, event(REPLY), event(None, "stop"), usage, b"data: [DONE]")
    parts, error = await read(self_hosted(body))
    assert (parts, error) == ([HEAD, TEXT], None)


@pytest.mark.parametrize(
    ("ending", "expected"),
    [
        pytest.param([event(None, "length")], LLMResponseError, id="token-limit"),
        pytest.param([], LLMResponseError, id="ends-without-a-reason"),
        pytest.param([b'data: {"error": {"message": "x"}}\n\n'], LLMResponseError, id="error"),
        pytest.param([b"data: {oops\n\n"], LLMResponseError, id="broken-event"),
        pytest.param([b'data: {"choices": [{}]}\n\n'], LLMResponseError, id="no-delta"),
        pytest.param([httpx.ReadTimeout("slow")], LLMTimeoutError, id="timeout"),
        pytest.param([httpx.ReadError("reset")], LLMUnavailableError, id="connection-lost"),
    ],
)
async def test_a_reply_can_break_off_after_some_text(
    ending: list[bytes | Exception], expected: type[LLMError]
) -> None:
    body = Body(event('{"ok": true, "numbers": [1, 12], "text": "It wei'), *ending)
    parts, error = await read(self_hosted(body))
    assert parts == [HEAD, "It wei"]
    assert type(error) is expected
    assert body.closed


async def test_stopping_early_closes_the_connection() -> None:
    body = Body(events(REPLY))
    async with aclosing(self_hosted(body).stream(QUESTION, Head)) as parts:
        assert await anext(parts) == HEAD
        assert not body.closed
    assert body.closed


# --- What each provider adds ---


def hosted(*outcomes: httpx.Response | Exception) -> tuple[HostedLLM, list[float]]:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    settings = HostedLLMSettings(provider="hosted", base_url=URL, model="m", api_key=SecretStr("k"))
    return HostedLLM(fake_http(*outcomes), settings, sleep=sleep), waits


async def test_hosted_retries_only_before_the_reply_starts() -> None:
    llm, waits = hosted(httpx.Response(429), httpx.Response(200, stream=Body(events(REPLY))))
    parts, error = await read(llm)
    assert (parts[0], error, waits) == (HEAD, None, [0.5])

    broken = Body(event(REPLY[:-5]), httpx.ReadError("reset"))
    llm, waits = hosted(httpx.Response(200, stream=broken), httpx.Response(200))
    parts, error = await read(llm)
    assert parts[0] == HEAD
    assert type(error) is LLMUnavailableError
    assert waits == []


def tunnel(*outcomes: httpx.Response | Exception) -> TunnelLLM:
    settings = TunnelLLMSettings(
        provider="tunnel", base_url=URL, model="m", api_key=SecretStr("k"), max_concurrency=1
    )
    return TunnelLLM(fake_http(*outcomes), settings, clock=lambda: 0.0)


async def test_tunnel_keeps_its_slot_until_the_stream_is_closed() -> None:
    llm = tunnel(*(httpx.Response(200, stream=Body(events(REPLY))) for _ in range(2)))
    async with aclosing(llm.stream(QUESTION, Head)) as parts:
        await anext(parts)
        assert llm._slots.locked()
    assert not llm._slots.locked()
    assert (await read(llm))[1] is None


async def test_tunnel_cools_down_after_a_failed_stream() -> None:
    llm = tunnel(httpx.ConnectError("off"))
    for _ in range(2):  # The second call would fail the fake if it reached the network.
        assert type((await read(llm))[1]) is LLMUnreachableError
