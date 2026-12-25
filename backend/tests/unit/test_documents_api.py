import uuid
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from docqa.db.models import Document, DocumentStatus
from docqa.main import build_app
from tests.fakes import fake_container


def make_document(day: int) -> Document:
    return Document(
        id=uuid.uuid4(),
        filename=f"day-{day}.pdf",
        media_type="application/pdf",
        sha256=str(day),
        status=DocumentStatus.READY,
        created_at=datetime(2026, 1, day, tzinfo=UTC),
    )


def test_list_and_get() -> None:
    old, new = make_document(1), make_document(2)
    client = TestClient(build_app(fake_container(documents=[old, new])))

    assert [d["filename"] for d in client.get("/documents").json()] == ["day-2.pdf", "day-1.pdf"]
    assert client.get(f"/documents/{old.id}").json()["id"] == str(old.id)


def test_delete_removes_the_document_once() -> None:
    document = make_document(1)
    client = TestClient(build_app(fake_container(documents=[document])))

    assert client.delete(f"/documents/{document.id}").status_code == 204
    assert client.get(f"/documents/{document.id}").status_code == 404
    assert client.delete(f"/documents/{document.id}").status_code == 404
