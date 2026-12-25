import uuid

import httpx2
import pytest
from fastapi.testclient import TestClient

from docqa.main import build_app
from tests.fakes import MAX_UPLOAD_BYTES, Fakes

NOTES = b"# Pump\n\nThe warranty is 24 months."


def log_in(fakes: Fakes, name: str = "anna") -> TestClient:
    client = TestClient(build_app(fakes.container))
    account = {"email": f"{name}@example.com", "password": "correct horse"}
    client.post("/api/auth/register", json=account)
    assert client.post("/api/auth/login", json=account).status_code == 200
    return client


def upload(client: TestClient, name: str = "notes.md", content: bytes = NOTES) -> httpx2.Response:
    response: httpx2.Response = client.post("/api/documents", files={"file": (name, content)})
    return response


def test_every_document_route_needs_a_login() -> None:
    client = TestClient(build_app(Fakes().container))
    url = f"/api/documents/{uuid.uuid4()}"
    assert upload(client).status_code == 401
    for method, path in [
        ("GET", "/api/documents"),
        ("GET", url),
        ("GET", f"{url}/chunks"),
        ("DELETE", url),
    ]:
        assert client.request(method, path).status_code == 401


def test_upload_stores_the_file_and_queues_a_job() -> None:
    fakes = Fakes()
    client = log_in(fakes)
    response = upload(client)
    assert response.status_code == 202
    body = response.json()
    assert (body["status"], body["media_type"]) == ("pending", "text/markdown")
    document_id = uuid.UUID(body["id"])
    assert fakes.storage.files == {document_id: NOTES}
    assert fakes.jobs.queued == [document_id]
    assert [d["id"] for d in client.get("/api/documents").json()] == [body["id"]]


def test_uploading_the_same_file_again_returns_the_first_document() -> None:
    fakes = Fakes()
    client = log_in(fakes)
    first = upload(client)
    second = upload(client, name="renamed.md")
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert len(fakes.jobs.queued) == 1


def test_users_cannot_reach_each_others_documents() -> None:
    fakes = Fakes()
    anna, bob = log_in(fakes, "anna"), log_in(fakes, "bob")
    url = f"/api/documents/{upload(anna).json()['id']}"

    assert bob.get("/api/documents").json() == []
    assert bob.get(url).status_code == 404
    assert bob.get(f"{url}/chunks").status_code == 404
    assert bob.delete(url).status_code == 404
    assert anna.get(url).status_code == 200
    # Bob's own copy of the same file is a separate document.
    assert upload(bob).status_code == 202


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("photo.png", b"\x89PNG", 415),
        ("fake.pdf", b"not a pdf", 415),
        ("binary.md", b"\x00\x01", 415),
        ("big.md", b"x" * (MAX_UPLOAD_BYTES + 1), 413),
    ],
)
def test_bad_files_are_refused(name: str, content: bytes, status: int) -> None:
    fakes = Fakes()
    assert upload(log_in(fakes), name, content).status_code == status
    assert fakes.documents.documents == {}


def test_a_failed_upload_leaves_nothing_behind() -> None:
    fakes = Fakes()
    client = log_in(fakes)
    fakes.jobs.available = False
    assert upload(client).status_code == 503
    assert fakes.documents.documents == {}
    assert fakes.storage.files == {}


def test_directories_are_removed_from_the_file_name() -> None:
    client = log_in(Fakes())
    assert upload(client, name="..\\..\\etc/notes.md").json()["filename"] == "notes.md"


def test_delete_removes_the_file_too() -> None:
    fakes = Fakes()
    client = log_in(fakes)
    url = f"/api/documents/{upload(client).json()['id']}"
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert fakes.storage.files == {}
