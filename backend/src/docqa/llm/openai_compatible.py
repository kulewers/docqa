"""LLM client for any server that implements the OpenAI chat completions API."""

from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from docqa.llm.base import LLMResponseError, LLMUnavailableError, Message

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class OpenAICompatibleClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        model: str,
        max_tokens: int,
        reasoning_effort: str | None = None,
    ) -> None:
        self._http = http
        self._model = model
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort

    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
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
        if self._reasoning_effort is not None:
            payload["reasoning_effort"] = self._reasoning_effort

        try:
            response = await self._http.post("chat/completions", json=payload)
        except httpx.TransportError as exc:
            raise LLMUnavailableError(f"LLM request failed: {type(exc).__name__}") from exc

        if response.status_code in RETRYABLE_STATUS:
            raise LLMUnavailableError(f"LLM returned HTTP {response.status_code}")
        if response.is_error:
            raise LLMResponseError(f"LLM returned HTTP {response.status_code}")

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

    async def is_available(self) -> bool:
        try:
            response = await self._http.get("models", timeout=3.0)
        except httpx.TransportError:
            return False
        return response.is_success
