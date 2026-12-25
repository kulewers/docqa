"""Runs against the whole stack: `docker compose up -d --build --wait`, then `pytest -m stack`."""

import os
import time
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.files import make_pdf

pytestmark = pytest.mark.stack


@pytest.fixture
def client() -> Iterator[httpx.Client]:
    base_url = os.environ.get("DOCQA_STACK_URL", "http://127.0.0.1:8000")
    account = {"email": f"{uuid.uuid4().hex}@example.com", "password": "correct horse"}
    with httpx.Client(base_url=base_url, timeout=15) as http:
        http.post("/api/auth/register", json=account).raise_for_status()
        http.post("/api/auth/login", json=account).raise_for_status()
        yield http


def upload_and_wait(client: httpx.Client, name: str, content: bytes) -> dict[str, Any]:
    response = client.post("/api/documents", files={"file": (name, content)})
    assert response.status_code == 202
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        document: dict[str, Any] = client.get(f"/api/documents/{response.json()['id']}").json()
        if document["status"] in ("ready", "failed"):
            return document
        time.sleep(0.2)
    pytest.fail("The document was not processed within 30 seconds")


def test_a_pdf_becomes_chunks_with_page_numbers(client: httpx.Client) -> None:
    content = make_pdf("The pump weighs 14 kg.", "The warranty is 24 months.")
    document = upload_and_wait(client, "manual.pdf", content)
    assert document["status"] == "ready"
    url = f"/api/documents/{document['id']}"
    chunks = client.get(f"{url}/chunks").json()
    assert [(c["page_number"], c["content"].strip()) for c in chunks] == [
        (1, "The pump weighs 14 kg."),
        (2, "The warranty is 24 months."),
    ]

    query = {"query": "How heavy is it?"}
    [best, *_] = client.post("/api/search", json=query).json()
    assert (best["document_id"], best["page_number"]) == (document["id"], 1)

    assert client.delete(url).status_code == 204
    assert client.post("/api/search", json=query).json() == []


def test_a_scanned_pdf_fails_with_a_reason(client: httpx.Client) -> None:
    document = upload_and_wait(client, "scan.pdf", make_pdf(""))
    assert document["status"] == "failed"
    assert "Scanned" in document["error"]
