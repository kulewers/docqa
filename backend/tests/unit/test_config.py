"""Switching provider must need nothing but environment variables."""

import importlib
import os

import pytest
from pydantic import ValidationError

import docqa.embeddings
from docqa.config import Settings
from docqa.llm.base import LLMClient
from docqa.llm.providers import HostedLLM, SelfHostedLLM, TunnelLLM, create_llm


def load(monkeypatch: pytest.MonkeyPatch, **llm: str) -> Settings:
    for name in list(os.environ):
        if name.startswith("DOCQA_"):
            monkeypatch.delenv(name)
    for name, value in llm.items():
        monkeypatch.setenv(f"DOCQA_LLM__{name.upper()}", value)
    return Settings(_env_file=None)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"provider": "self_hosted", "base_url": "http://gpu:8080/v1"}, SelfHostedLLM),
        ({"provider": "tunnel", "base_url": "http://pc:8080/v1", "api_key": "k"}, TunnelLLM),
        ({"provider": "hosted", "base_url": "https://api.test/v1", "api_key": "k"}, HostedLLM),
    ],
)
async def test_provider_picks_the_class(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: type[LLMClient]
) -> None:
    llm = create_llm(load(monkeypatch, model="m", **env).llm)
    assert type(llm) is expected
    await llm.aclose()


@pytest.mark.parametrize(
    "env",
    [
        pytest.param({}, id="nothing-configured"),
        pytest.param({"provider": "magic", "base_url": "http://x"}, id="unknown-provider"),
        pytest.param({"provider": "tunnel", "base_url": "http://pc/v1"}, id="tunnel-without-key"),
        pytest.param(
            {"provider": "hosted", "base_url": "http://api.test/v1", "api_key": "k"},
            id="hosted-without-https",
        ),
        pytest.param(
            {"provider": "self_hosted", "base_url": "http://gpu/v1", "max_attempts": "3"},
            id="field-of-another-provider",
        ),
    ],
)
def test_bad_configuration_stops_startup(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    with pytest.raises(ValidationError):
        load(monkeypatch, model="m", **env)


def test_api_key_is_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {"provider": "hosted", "base_url": "https://api.test/v1", "api_key": "top-secret"}
    assert "top-secret" not in repr(load(monkeypatch, model="m", **env))


def test_onnx_runtime_does_not_report_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY", raising=False)
    importlib.reload(docqa.embeddings)
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
