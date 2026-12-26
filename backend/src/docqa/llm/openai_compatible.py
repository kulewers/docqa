"""The part every provider shares: the OpenAI chat completions protocol."""

from collections.abc import AsyncGenerator, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager, nullcontext
from typing import Any

import httpx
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


class OpenAICompatibleClient(LLMClient):
    """Template method: `generate` and `stream` are fixed. Subclasses add their policy.

    They override `_send` to decide what happens when a request fails, and `_slot` to limit how many
    run at once.
    """

    def __init__(self, http: httpx.AsyncClient, settings: BaseLLMSettings) -> None:
        self._http = http
        self._settings = settings

    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        async with self._slot():
            response = await self._send(self._build_payload(messages, output))
        return self._parse(response, output)

    async def stream[H: BaseModel](
        self, messages: list[Message], head: type[H]
    ) -> AsyncGenerator[H | str]:
        reply = StreamedReply(head)
        payload = self._build_payload(messages, reply.output) | {"stream": True}
        finish_reason = None
        async with self._slot():
            # A policy can retry this line only. Once text is out, starting over would repeat it.
            response = await self._send(payload)
            try:
                with _translated_errors():
                    async for event in read_events(response.aiter_bytes()):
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
    def _parse[T: BaseModel](response: httpx.Response, output: type[T]) -> T:
        try:
            choice = response.json()["choices"][0]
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
