from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from docqa.api.limits import MAX_JSON_BYTES
from docqa.main import build_app
from tests.fakes import Fakes

MAX_UPLOAD_BYTES = 200_000


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(Fakes().container, max_upload_bytes=MAX_UPLOAD_BYTES))


def in_pieces(size: int) -> Iterator[bytes]:
    """Sent without a Content-Length."""
    for _ in range(0, size, 10_000):
        yield b"x" * 10_000


@pytest.mark.parametrize("path", ["/api/auth/login", "/api/search", "/api/documents/"])
def test_a_body_with_a_known_size_is_refused_at_once(client: TestClient, path: str) -> None:
    size = MAX_JSON_BYTES + MAX_UPLOAD_BYTES + 1
    response = client.post(path, content=b"x" * size, follow_redirects=False)
    assert response.status_code == 413
    assert response.json() == {"detail": "The request is too large"}


def test_a_body_of_unknown_size_is_counted(client: TestClient) -> None:
    headers = {"content-type": "application/json"}
    response = client.post(
        "/api/auth/login", content=in_pieces(MAX_JSON_BYTES * 2), headers=headers
    )
    assert response.status_code == 413
    form = {"content-type": "multipart/form-data; boundary=x"}
    too_much = in_pieces((MAX_UPLOAD_BYTES + MAX_JSON_BYTES) * 2)
    assert client.post("/api/documents", content=too_much, headers=form).status_code == 413


def test_uploads_may_be_larger_than_other_requests(client: TestClient) -> None:
    file = {"file": ("notes.md", b"x" * MAX_UPLOAD_BYTES)}
    assert client.post("/api/documents", files=file).status_code == 401
