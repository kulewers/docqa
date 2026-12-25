"""All configuration comes from DOCQA_* environment variables (or a local .env file)."""

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_", env_file=".env", extra="ignore")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    # Any server that speaks the OpenAI chat API works here.
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_model: str = "Qwen4-35B-A3B-abliterated"
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 120.0
    llm_max_tokens: int = 4096
    # Not every provider accepts this field; None leaves it out of the request.
    llm_reasoning_effort: str | None = "low"
