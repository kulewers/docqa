"""Runs against the whole stack: `docker compose up -d --build --wait`, then `pytest -m stack`."""

from collections.abc import Iterator

import httpx
import pytest

from tests.files import make_pdf
from tests.stack_client import new_user, upload_and_wait

pytestmark = pytest.mark.stack


@pytest.fixture
def client() -> Iterator[httpx.Client]:
    with new_user() as http:
        yield http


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
    [best, *_] = client.post("/api/search", json={"query": "warranties"}).json()
    assert best["page_number"] == 2

    assert client.delete(url).status_code == 204
    assert client.post("/api/search", json=query).json() == []


def test_a_scanned_pdf_fails_with_a_reason(client: httpx.Client) -> None:
    document = upload_and_wait(client, "scan.pdf", make_pdf(""))
    assert document["status"] == "failed"
    assert "Scanned" in document["error"]
