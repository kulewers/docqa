import pytest
from fastapi.testclient import TestClient

from docqa.main import build_app
from tests.fakes import fake_container


def test_liveness_ignores_outages() -> None:
    client = TestClient(build_app(fake_container(llm_up=False, database_up=False)))
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("database_up", "llm_up", "code", "status"),
    [
        (True, True, 200, "ok"),
        (True, False, 200, "degraded"),
        (False, True, 503, "unavailable"),
        (False, False, 503, "unavailable"),
    ],
)
def test_readiness(database_up: bool, llm_up: bool, code: int, status: str) -> None:
    client = TestClient(build_app(fake_container(llm_up=llm_up, database_up=database_up)))
    response = client.get("/readyz")
    assert response.status_code == code
    assert response.json() == {
        "status": status,
        "database": "up" if database_up else "down",
        "llm": "up" if llm_up else "down",
    }


def test_each_response_has_its_own_request_id() -> None:
    client = TestClient(build_app(fake_container()))
    ids = {client.get("/healthz").headers["X-Request-ID"] for _ in range(2)}
    assert len(ids) == 2
