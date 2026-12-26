"""Checks the running production stack from outside.

The rate limits count these requests too. After several runs, restart Traefik to reset them.
"""

import json
import ssl

import httpx
import pytest

from tests.stack_client import BASE_URL, new_user, stack_client, upload_and_wait

pytestmark = pytest.mark.production


def test_plain_http_leads_to_https() -> None:
    response = httpx.get(BASE_URL.replace("https://", "http://") + "/documents")
    assert response.status_code == 301
    assert response.headers["location"] == f"{BASE_URL}/documents"


@pytest.mark.filterwarnings("ignore:ssl.TLSVersion")
def test_old_tls_versions_are_refused() -> None:
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    # Without this, our own side would refuse the old version.
    context.set_ciphers("ALL:@SECLEVEL=0")
    context.minimum_version = context.maximum_version = ssl.TLSVersion.TLSv1_1
    # "Alert" means that the server refused.
    with pytest.raises(httpx.ConnectError, match="alert protocol version"):
        httpx.get(BASE_URL, verify=context)


@pytest.mark.parametrize("path", ["/", "/api/auth/me"])
def test_every_answer_has_the_security_headers(path: str) -> None:
    with stack_client() as client:
        headers = client.get(path).headers
    assert "script-src" not in headers["content-security-policy"]
    assert headers["content-security-policy"].startswith("default-src 'self';")
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "server" not in headers


@pytest.mark.parametrize("path", ["/docs", "/openapi.json", "/healthz", "/readyz", "/chat/1"])
def test_internal_pages_are_not_public(path: str) -> None:
    """Everything outside /api is a page of the interface."""
    with stack_client() as client:
        response = client.get(path)
    assert '<div id="root">' in response.text
    assert response.headers["cache-control"] == "no-cache"


def test_other_host_names_are_unknown() -> None:
    with stack_client() as client:
        assert client.get("/", headers={"host": "other.example.com"}).status_code == 404


def test_the_login_cookie_is_protected() -> None:
    with new_user() as client:
        email = client.get("/api/auth/me").json()["email"]
        account = {"email": email, "password": "correct horse"}
        cookie = client.post("/api/auth/login", json=account).headers["set-cookie"].lower()
    assert all(flag in cookie for flag in ("; secure", "; httponly", "; samesite=lax"))


def test_huge_requests_are_refused() -> None:
    with stack_client() as client:
        response = client.post("/api/search", content=b"x" * 1_000_000)
        assert response.status_code == 413
        response = client.post("/api/documents", files={"file": ("a.md", b"x" * 27_000_000)})
        assert response.status_code == 413


def test_answers_arrive_in_pieces() -> None:
    with new_user() as client:
        text = b"# Pump\n\nThe X200 pump weighs 14 kg without packaging and is painted blue."
        assert upload_and_wait(client, "pump.md", text)["status"] == "ready"
        url = f"/api/conversations/{client.post('/api/conversations').json()['id']}/questions"
        question = {"question": "How heavy is the X200 pump, and which color does it have?"}
        with client.stream("POST", url, json=question) as response:
            pieces = [piece.decode() for piece in response.iter_raw()]
    assert len(pieces) > 3
    assert pieces[0].startswith(("event: start", "event: searching"))
    assert json.loads(pieces[-1].split("data: ")[-1])["answerable"] is True


def test_guessing_passwords_is_slowed_down() -> None:
    """Last, because it uses up the logins of this minute."""
    account = {"email": "nobody@example.com", "password": "wrong password"}
    with stack_client() as client:
        codes = [client.post("/api/auth/login", json=account).status_code for _ in range(15)]
        assert client.get("/api/auth/me").status_code == 401  # Other requests still work.
    assert set(codes) == {401, 429}
    assert codes[-1] == 429
