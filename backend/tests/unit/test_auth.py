from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from docqa.auth.service import AuthService
from docqa.config import AuthSettings
from docqa.main import build_app
from tests.fakes import Fakes, InMemoryUserRepository

ANNA = {"email": "anna@example.com", "password": "correct horse"}


def test_register_login_and_logout() -> None:
    client = TestClient(build_app(Fakes().container))
    assert client.get("/api/auth/me").status_code == 401

    registered = client.post("/api/auth/register", json=ANNA)
    assert registered.status_code == 201
    assert "password" not in registered.text

    login = client.post("/api/auth/login", json=ANNA)
    assert login.status_code == 200
    cookie = login.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert client.get("/api/auth/me").json()["email"] == "anna@example.com"

    token = client.cookies["docqa_session"]
    assert client.post("/api/auth/logout").status_code == 204
    # The token itself must be dead, not just missing from this browser.
    client.cookies.set("docqa_session", token)
    assert client.get("/api/auth/me").status_code == 401


def test_email_addresses_ignore_case() -> None:
    client = TestClient(build_app(Fakes().container))
    client.post("/api/auth/register", json=ANNA)
    shouting = {**ANNA, "email": "ANNA@example.com"}
    assert client.post("/api/auth/register", json=shouting).status_code == 409
    assert client.post("/api/auth/login", json=shouting).status_code == 200


def test_wrong_password_and_unknown_user_look_the_same() -> None:
    client = TestClient(build_app(Fakes().container))
    client.post("/api/auth/register", json=ANNA)
    wrong = client.post("/api/auth/login", json={**ANNA, "password": "wrong password"})
    unknown = client.post("/api/auth/login", json={**ANNA, "email": "bob@example.com"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_short_passwords_and_closed_registration_are_refused() -> None:
    client = TestClient(build_app(Fakes().container))
    assert client.post("/api/auth/register", json={**ANNA, "password": "x"}).status_code == 422
    closed = TestClient(build_app(Fakes(registration_open=False).container))
    assert closed.post("/api/auth/register", json=ANNA).status_code == 403


async def test_sessions_expire() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    auth = AuthService(InMemoryUserRepository(), AuthSettings(session_days=14), now=lambda: now)
    await auth.register(**ANNA)
    _, token = await auth.login(**ANNA)
    now += timedelta(days=13)
    assert await auth.authenticate(token) is not None
    now += timedelta(days=1)
    assert await auth.authenticate(token) is None
