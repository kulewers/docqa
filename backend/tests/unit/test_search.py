import uuid

from fastapi.testclient import TestClient

from docqa.main import build_app
from docqa.retrieval.search import SearchHit
from tests.fakes import Fakes

HIT = SearchHit(
    chunk_id=uuid.uuid4(),
    document_id=uuid.uuid4(),
    filename="manual.pdf",
    content="The pump weighs 14 kg.",
    page_number=3,
    heading=None,
    score=0.8,
)


def test_search_needs_a_login() -> None:
    client = TestClient(build_app(Fakes().container))
    assert client.post("/api/search", json={"query": "weight"}).status_code == 401


def test_search_uses_the_logged_in_user() -> None:
    fakes = Fakes()
    fakes.retriever.hits = [HIT]
    client = TestClient(build_app(fakes.container))
    account = {"email": "anna@example.com", "password": "correct horse"}
    user_id = client.post("/api/auth/register", json=account).json()["id"]
    client.post("/api/auth/login", json=account)

    [result] = client.post("/api/search", json={"query": "How heavy?", "limit": 3}).json()
    assert (result["filename"], result["page_number"], result["score"]) == ("manual.pdf", 3, 0.8)
    assert fakes.retriever.calls == [(uuid.UUID(user_id), "How heavy?", 3)]

    assert client.post("/api/search", json={"query": ""}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "limit": 1000}).status_code == 422
