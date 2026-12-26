"""All configuration comes from DOCQA_* environment variables (or a local .env file).

The LLM settings are a tagged union: DOCQA_LLM__PROVIDER picks one class below, and only that
class's fields are accepted. A wrong combination stops the app at startup, not on first use.

The other groups are separate classes, so each process loads only what it needs. The worker, for
example, runs without any LLM configured.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseLLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    # For a whole reply, or between two pieces of a streamed one.
    timeout_seconds: PositiveFloat = 120.0
    max_tokens: PositiveInt = 4096
    # Not every server accepts this field; None leaves it out of the request.
    reasoning_effort: str | None = None
    # Lower values make answers vary less. None leaves the choice to the server.
    temperature: float | None = Field(default=None, ge=0, le=2)


class SelfHostedLLMSettings(BaseLLMSettings):
    """A server we run on this machine or on a private network, such as a GPU instance."""

    provider: Literal["self_hosted"]
    base_url: str = Field(pattern=r"^https?://")
    api_key: SecretStr | None = None


class TunnelLLMSettings(BaseLLMSettings):
    """A PC at home, reached through an encrypted tunnel. It may be off at any moment."""

    provider: Literal["tunnel"]
    base_url: str = Field(pattern=r"^https?://")
    api_key: SecretStr
    connect_timeout_seconds: PositiveFloat = 2.0
    max_concurrency: PositiveInt = 2
    cooldown_seconds: PositiveFloat = 30.0


class HostedLLMSettings(BaseLLMSettings):
    """A commercial API on the public internet."""

    provider: Literal["hosted"]
    base_url: str = Field(pattern=r"^https://")
    api_key: SecretStr
    max_attempts: PositiveInt = 3


LLMSettings = Annotated[
    SelfHostedLLMSettings | TunnelLLMSettings | HostedLLMSettings,
    Field(discriminator="provider"),
]


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_DB_", env_file=".env", extra="ignore")

    url: SecretStr
    pool_size: PositiveInt = 5


class LoggingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_LOG_", env_file=".env", extra="ignore")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    as_json: bool = True


class TelemetrySettings(BaseSettings):
    """Where metrics, logs and traces go. Without an address, that kind is not sent."""

    model_config = SettingsConfigDict(
        env_prefix="DOCQA_TELEMETRY_", env_file=".env", extra="ignore"
    )

    traces_url: str | None = Field(default=None, pattern=r"^https?://")
    metrics_url: str | None = Field(default=None, pattern=r"^https?://")
    logs_url: str | None = Field(default=None, pattern=r"^https?://")
    metrics_interval_seconds: PositiveFloat = 15


class QueueSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_QUEUE_", env_file=".env", extra="ignore")

    url: SecretStr


class StorageSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_STORAGE_", env_file=".env", extra="ignore")

    path: Path
    max_upload_bytes: PositiveInt = 25 * 1024 * 1024


class ChunkingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_CHUNKING_", env_file=".env", extra="ignore")

    max_chars: PositiveInt = 1200
    overlap_chars: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def overlap_must_be_smaller(self) -> Self:
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")
        return self


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCQA_EMBEDDING_", env_file=".env", extra="ignore"
    )

    model_dir: Path
    batch_size: PositiveInt = 16
    # Per process. Two worker processes with two threads each keep four cores busy.
    threads: PositiveInt = 2


class AnsweringSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCQA_ANSWERING_", env_file=".env", extra="ignore"
    )

    # "agentic" lets the model search again for what is still missing. "single" searches once, which
    # is faster but misses more answers that need several passages.
    search: Literal["single", "agentic"] = "agentic"
    # How many passages the first search gives to the model.
    passages: PositiveInt = 6
    # Only for "agentic": how often it may search, and how many passages each later search adds.
    max_rounds: PositiveInt = 3
    extra_passages: PositiveInt = 3
    # How many earlier questions and answers help to understand a follow-up.
    history_turns: PositiveInt = 5


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_AUTH_", env_file=".env", extra="ignore")

    registration_open: bool = True
    session_days: PositiveInt = 14
    # Browsers then send the cookie over HTTPS only. Turned off for local development.
    cookie_secure: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCQA_", env_nested_delimiter="__", env_file=".env", extra="ignore"
    )

    llm: LLMSettings
