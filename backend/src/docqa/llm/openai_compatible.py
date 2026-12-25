"""The part every provider shares: the OpenAI chat completions protocol."""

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


class OpenAICompatibleClient(LLMClient):
    """Template method: `generate` is fixed, and subclasses override `_send` to add a policy."""

    def __init__(self, http: httpx.AsyncClient, settings: BaseLLMSettings) -> None:
        self._http = http
        self._settings = settings

    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        response = await self._send(self._build_payload(messages, output))
        return self._parse(response, output)

    async def is_available(self) -> bool:
        try:
            response = await self._http.get("models", timeout=3.0)
        except httpx.TransportError:
            return False
        return response.is_success

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _send(self, payload: dict[str, Any]) -> httpx.Response:
        """Make one attempt and translate transport failures into our own errors."""
        try:
            response = await self._http.post("chat/completions", json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnreachableError("Could not connect to the LLM") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("The LLM took too long to reply") from exc
        except httpx.TransportError as exc:
            raise LLMUnavailableError(f"LLM request failed: {type(exc).__name__}") from exc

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
        return payload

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
