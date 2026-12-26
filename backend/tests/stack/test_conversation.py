"""A whole conversation through the running compose stack, including the real model."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.files import make_pdf
from tests.stack_client import new_user, upload_and_wait

pytestmark = pytest.mark.stack


@pytest.fixture
def client() -> Iterator[httpx.Client]:
    with new_user() as http:
        # The production stack does not show this page, and needs the LLM.
        ready = http.get("/readyz")
        if "json" in ready.headers["content-type"] and ready.json()["llm"] != "up":
            pytest.skip("The LLM server is not running")
        yield http


def ask(client: httpx.Client, url: str, question: str) -> list[tuple[str, Any]]:
    """Without the further searches, because the model decides whether there are any."""
    events, name = [], ""
    with client.stream("POST", f"{url}/questions", json={"question": question}) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: ") and name != "searching":
                events.append((name, json.loads(line.removeprefix("data: "))))
    return events


def test_a_conversation_with_a_follow_up(client: httpx.Client) -> None:
    manual = make_pdf("The X200 pump weighs 14 kg.", "The X200 pump has a 24 month warranty.")
    document = upload_and_wait(client, "manual.pdf", manual)
    url = f"/api/conversations/{client.post('/api/conversations').json()['id']}"

    events = ask(client, url, "How long is the warranty of the X200 pump?")
    names = [name for name, _ in events]
    assert (names[0], names[-1], set(names[1:-1])) == ("start", "done", {"text"})
    [citation] = events[0][1]["citations"]
    assert citation["page_number"] == 2
    assert "24 month" in citation["quotes"][0]
    assert "24" in events[-1][1]["answer"]

    follow_up = ask(client, url, "And how heavy is it?")
    assert "X200" in follow_up[0][1]["standalone_question"]
    [citation] = follow_up[0][1]["citations"]
    assert (citation["document_id"], citation["page_number"]) == (document["id"], 1)

    unknown = ask(client, url, "Who is the CEO of the company?")
    assert (unknown[0][1]["answerable"], unknown[0][1]["citations"]) == (False, [])

    turns = client.get(url).json()["turns"]
    assert turns == [events[-1][1], follow_up[-1][1], unknown[-1][1]]

    # Deleting the document takes its text out of the conversation, but not the answers.
    assert client.delete(f"/api/documents/{document['id']}").status_code == 204
    turn = client.get(url).json()["turns"][0]
    assert turn["answer"] == events[-1][1]["answer"]
    [citation] = turn["citations"]
    assert (citation["filename"], citation["page_number"]) == ("manual.pdf", 2)
    assert (citation["content"], citation["quotes"]) == (None, [])
