import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from docqa.llm.base import Message
from docqa.main import create_app


class FakeLLM:
    def __init__(self, *, available: bool) -> None:
        self.available = available

    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        raise NotImplementedError

    async def is_available(self) -> bool:
        return self.available


def test_liveness_ignores_an_llm_outage() -> None:
    with TestClient(create_app(llm=FakeLLM(available=False))) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("available", "expected"),
    [(True, {"status": "ok", "llm": "up"}), (False, {"status": "degraded", "llm": "down"})],
)
def test_readiness_reports_the_llm(available: bool, expected: dict[str, str]) -> None:
    with TestClient(create_app(llm=FakeLLM(available=available))) as client:
        response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == expected


def test_each_response_has_its_own_request_id() -> None:
    with TestClient(create_app(llm=FakeLLM(available=True))) as client:
        ids = {client.get("/healthz").headers["X-Request-ID"] for _ in range(2)}
    assert len(ids) == 2
