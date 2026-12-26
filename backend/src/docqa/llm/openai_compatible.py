"""The part every provider shares: the OpenAI chat completions protocol."""

import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager, nullcontext
from typing import Any

import httpx
from opentelemetry.trace import SpanKind
from pydantic import BaseModel, SecretStr, ValidationError

from docqa.config import BaseLLMSettings
from docqa.llm.base import (
    LLMClient,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    LLMUnreachableError,
    Message,
)
from docqa.llm.streaming import StreamedReply, read_events
from docqa.telemetry import llm_duration, llm_tokens, mark_failed, tracer

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def build_http_client(
    base_url: str, api_key: SecretStr | None, *, timeout: float, connect_timeout: float = 5.0
) -> httpx.AsyncClient:
    headers = {}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
    return httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=httpx.Timeout(timeout, connect=connect_timeout),
    )


@contextmanager
def _translated_errors() -> Iterator[None]:
    """Turn transport failures into our own errors."""
    try:
        yield
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise LLMUnreachableError("Could not connect to the LLM") from exc
    except httpx.TimeoutException as exc:
        raise LLMTimeoutError("The LLM took too long to reply") from exc
    except httpx.TransportError as exc:
        raise LLMUnavailableError(f"LLM request failed: {type(exc).__name__}") from exc


class _Call:
    """Measures one call. `purpose` is the name of the reply we ask for, such as "SearchPlan"."""

    def __init__(self, model: str, purpose: str) -> None:
        self._labels = {"gen_ai.request.model": model, "purpose": purpose}
        self._usage: dict[str, Any] = {}

    def read_usage(self, reply: Any) -> None:
        """Token counts are optional, so a reply without them is fine."""
        usage = reply.get("usage") if isinstance(reply, dict) else None
        if isinstance(usage, dict):
            # Replaces an earlier count: some servers repeat the total in every event.
            self._usage = usage

    @contextmanager
    def measured(self) -> Iterator[None]:
        # Not the current span, because this is also used in an async generator.
        span = tracer.start_span(
            f"llm {self._labels['purpose']}", kind=SpanKind.CLIENT, attributes=self._labels
        )
        start = time.perf_counter()
        outcome = "stopped"  # We closed it early, because the user left or had no use for the rest.
        try:
            yield
            outcome = "ok"
        except Exception as exc:
            outcome = type(exc).__name__
            mark_failed(span, exc)
            raise
        finally:
            for kind, name in (("input", "prompt_tokens"), ("output", "completion_tokens")):
                count = self._usage.get(name)
                if isinstance(count, int) and count >= 0:
                    llm_tokens.add(count, self._labels | {"type": kind})
                    span.set_attribute(f"gen_ai.usage.{kind}_tokens", count)
            span.set_attribute("outcome", outcome)
            llm_duration.record(time.perf_counter() - start, self._labels | {"outcome": outcome})
            span.end()


class OpenAICompatibleClient(LLMClient):
    """Template method: `generate` and `stream` are fixed. Subclasses add their policy.

    They override `_send` to decide what happens when a request fails, and `_slot` to limit how many
    run at once.
    """

    def __init__(self, http: httpx.AsyncClient, settings: BaseLLMSettings) -> None:
        self._http = http
        self._settings = settings

    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        call = _Call(self._settings.model, output.__name__)
        with call.measured():
            async with self._slot():
                response = await self._send(self._build_payload(messages, output))
            return self._parse(response, output, call)

    async def stream[H: BaseModel](
        self, messages: list[Message], head: type[H]
    ) -> AsyncGenerator[H | str]:
        reply = StreamedReply(head)
        payload = self._build_payload(messages, reply.output) | {
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        finish_reason = None
        call = _Call(self._settings.model, head.__name__)
        with call.measured():
            async with self._slot():
                # A policy can retry this line only. Starting over later would repeat text.
                response = await self._send(payload)
                try:
                    with _translated_errors():
                        async for event in read_events(response.aiter_bytes()):
                            call.read_usage(event)
                            piece, reason = self._parse_event(event)
                            finish_reason = reason or finish_reason
                            for part in reply.feed(piece):
                                yield part
                finally:
                    await response.aclose()
            for part in reply.finish(finish_reason):
                yield part

    async def is_available(self) -> bool:
        try:
            response = await self._http.get("models", timeout=3.0)
        except httpx.TransportError:
            return False
        return response.is_success

    async def aclose(self) -> None:
        await self._http.aclose()

    def _slot(self) -> AbstractAsyncContextManager[None]:
        """Held for a whole reply, including the time it takes to stream it."""
        return nullcontext()

    async def _send(self, payload: dict[str, Any]) -> httpx.Response:
        """Make one attempt. A streamed response is still open, and the caller must close it."""
        request = self._http.build_request("POST", "chat/completions", json=payload)
        with _translated_errors():
            response = await self._http.send(request, stream=payload.get("stream", False))
        if response.is_error:
            await response.aclose()
        if response.status_code in RETRYABLE_STATUS:
            raise LLMUnavailableError(f"LLM returned HTTP {response.status_code}")
        if response.is_error:
            raise LLMResponseError(f"LLM returned HTTP {response.status_code}")
        return response

    def _build_payload(self, messages: list[Message], output: type[BaseModel]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": self._settings.max_tokens,
            "messages": [message.model_dump() for message in messages],
            # The server constrains decoding to this schema, so the reply is valid JSON.
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": output.__name__,
                    "strict": True,
                    "schema": output.model_json_schema(),
                },
            },
        }
        if self._settings.reasoning_effort is not None:
            payload["reasoning_effort"] = self._settings.reasoning_effort
        if self._settings.temperature is not None:
            payload["temperature"] = self._settings.temperature
        return payload

    @staticmethod
    def _parse_event(event: dict[str, Any]) -> tuple[str, str | None]:
        """Return the new content, if any, and the reason why the model stopped, if it did."""
        try:
            if not event["choices"]:  # Some servers end with an event that only counts tokens.
                return "", None
            choice = event["choices"][0]
            return choice["delta"].get("content") or "", choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMResponseError("LLM stream does not have the expected shape") from exc

    @staticmethod
    def _parse[T: BaseModel](response: httpx.Response, output: type[T], call: _Call) -> T:
        try:
            body = response.json()
            call.read_usage(body)
            choice = body["choices"][0]
            finish_reason = choice["finish_reason"]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("LLM reply does not have the expected shape") from exc

        # A reply cut off at max_tokens is incomplete even when it happens to parse.
        if finish_reason != "stop":
            raise LLMResponseError(f"LLM stopped early: {finish_reason}")
        try:
            return output.model_validate_json(content)
        except ValidationError as exc:
            raise LLMResponseError(f"LLM reply is not a valid {output.__name__}") from exc
