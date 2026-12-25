"""Turns a JSON reply that is still being written into a checked head, followed by text."""

import json
from collections.abc import AsyncIterable, AsyncIterator, Iterator
from typing import Any

from pydantic import BaseModel, ValidationError, create_model
from pydantic_core import from_json

from docqa.llm.base import LLMResponseError


async def read_events(chunks: AsyncIterable[bytes]) -> AsyncIterator[dict[str, Any]]:
    """Decode the `data:` lines of a chat completions stream."""
    # httpx's aiter_lines also splits at characters such as U+2028, which JSON strings may contain.
    buffer = b""
    async for chunk in chunks:
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            data = line.removeprefix(b"data:").strip()
            if not line.startswith(b"data:") or not data:
                continue
            if data == b"[DONE]":
                return
            try:
                event = json.loads(data)
            except ValueError as exc:
                raise LLMResponseError("LLM stream contains invalid JSON") from exc
            if not isinstance(event, dict) or "error" in event:
                raise LLMResponseError("LLM reported an error in the middle of its reply")
            yield event


class StreamedReply[H: BaseModel]:
    """Collects the pieces of one reply: the fields of `head`, then a string called `text`.

    Nothing is released before every field of the head is complete and valid. A server that ignores
    the order of the fields therefore costs speed, but never correctness.
    """

    def __init__(self, head: type[H]) -> None:
        self._head_model = head
        # Pydantic puts inherited fields first, so the schema asks for the head before the text.
        self.output = create_model(head.__name__, __base__=head, text=(str, ...))
        self._json = ""
        self._head: H | None = None
        self._text = ""

    def feed(self, piece: str) -> Iterator[H | str]:
        """Add a piece, and return what it completed."""
        self._json += piece
        if not self._json.strip():
            return
        try:
            # Parses from the start each time. Replies are limited by max_tokens, so that is cheap.
            fields = from_json(self._json, allow_partial="trailing-strings")
        except ValueError as exc:
            raise LLMResponseError("LLM reply is not valid JSON") from exc
        if not isinstance(fields, dict):
            raise LLMResponseError("LLM reply is not a JSON object")
        # The last field may still be growing: "[1" parses as [1], but can become [12].
        yield from self._release(fields, complete=set(list(fields)[:-1]))

    def finish(self, finish_reason: str | None) -> Iterator[H | str]:
        """Check the whole reply. What was released earlier must agree with it."""
        # A reply cut off at max_tokens is incomplete even when it happens to parse.
        if finish_reason != "stop":
            raise LLMResponseError(f"LLM stopped early: {finish_reason}")
        try:
            reply = self.output.model_validate_json(self._json)
        except ValidationError as exc:
            name = self._head_model.__name__
            raise LLMResponseError(f"LLM reply is not a valid {name}") from exc
        fields = reply.model_dump()
        yield from self._release(fields, complete=set(fields))
        if self._validate_head(fields) != self._head:
            raise LLMResponseError("LLM changed its reply while writing it")

    def _release(self, fields: dict[str, Any], complete: set[str]) -> Iterator[H | str]:
        if self._head is None:
            if not self._head_model.model_fields.keys() <= complete:
                return
            self._head = self._validate_head(fields)
            yield self._head
        text = fields.get("text", "")
        if not isinstance(text, str) or not text.startswith(self._text):
            raise LLMResponseError("LLM changed its reply while writing it")
        new = text[len(self._text) :]
        self._text = text
        if new:
            yield new

    def _validate_head(self, fields: dict[str, Any]) -> H:
        try:
            return self._head_model.model_validate(
                {name: fields[name] for name in self._head_model.model_fields}
            )
        except ValidationError as exc:
            name = self._head_model.__name__
            raise LLMResponseError(f"LLM reply is not a valid {name}") from exc
