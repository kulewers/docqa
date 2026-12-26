"""What the stack tests share."""

import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest

BASE_URL = os.environ.get("DOCQA_STACK_URL", "http://127.0.0.1:8000")


def stack_client() -> httpx.Client:
    # On a development PC, the production stack has a self-signed certificate.
    is_local = httpx.URL(BASE_URL).host in ("localhost", "127.0.0.1")
    return httpx.Client(base_url=BASE_URL, timeout=60, verify=not is_local)


@contextmanager
def new_user() -> Iterator[httpx.Client]:
    """A client that is logged in as a new user."""
    account = {"email": f"{uuid.uuid4().hex}@example.com", "password": "correct horse"}
    with stack_client() as http:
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
