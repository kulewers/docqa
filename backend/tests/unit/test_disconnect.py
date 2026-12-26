"""A client that leaves while the model is still thinking must not keep the model busy.

These tests call the complete app, because its middleware changes how a disconnect arrives.
"""

import asyncio
import json
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.types import Message as AsgiMessage

from docqa.llm.base import Message
from docqa.main import build_app
from tests.fakes import FakeLLM, Fakes
from tests.unit.test_conversations_api import make_hit


class SlowLLM(FakeLLM):
    """Never writes anything until it is allowed to."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.may_write = asyncio.Event()

    async def stream[H: BaseModel](
        self, messages: list[Message], head: type[H]
    ) -> AsyncGenerator[H | str]:
        try:
            self.started.set()
            await self.may_write.wait()
            yield head.model_validate({"answerable": False, "citations": []})
        finally:
            self.stream_closed = True


class Visitor:
    """Sends one question and can leave at any time, unlike the usual test client."""

    def __init__(self, app: FastAPI) -> None:
        account = {"email": "anna@example.com", "password": "correct horse"}
        client = TestClient(app)
        client.post("/api/auth/register", json=account)
        client.post("/api/auth/login", json=account)
        self._path = (
            f"/api/conversations/{client.post('/api/conversations').json()['id']}/questions"
        )
        self._cookie = "; ".join(f"{name}={value}" for name, value in client.cookies.items())
        self._app = app
        self._body = [json.dumps({"question": "Which color?"}).encode()]
        self.left = asyncio.Event()
        self.received = b""

    async def ask(self) -> None:
        headers = {"content-type": "application/json", "cookie": self._cookie}
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": self._path,
            "query_string": b"",
            "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
        }
        await self._app(scope, self._receive, self._send)

    async def _receive(self) -> AsgiMessage:
        if self._body:
            return {"type": "http.request", "body": self._body.pop(), "more_body": False}
        await self.left.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: AsgiMessage) -> None:
        self.received += message.get("body", b"")


def set_up() -> tuple[SlowLLM, Visitor]:
    fakes = Fakes()
    llm = SlowLLM()
    fakes.container.answers._llm = llm
    fakes.retriever.hits = [make_hit("The pump is blue.", 1)]
    return llm, Visitor(build_app(fakes.container))


async def test_leaving_before_the_first_event_stops_the_model() -> None:
    llm, visitor = set_up()
    async with asyncio.timeout(5):
        asking = asyncio.create_task(visitor.ask())
        await llm.started.wait()
        assert not llm.stream_closed
        visitor.left.set()
        await asking
    assert llm.stream_closed


async def test_a_visitor_who_waits_gets_the_answer() -> None:
    llm, visitor = set_up()
    async with asyncio.timeout(5):
        asking = asyncio.create_task(visitor.ask())
        await llm.started.wait()
        await asyncio.sleep(0.05)
        llm.may_write.set()
        await asking
    assert b"event: done" in visitor.received
