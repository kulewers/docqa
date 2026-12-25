"""All configuration comes from DOCQA_* environment variables (or a local .env file).

The LLM settings are a tagged union: DOCQA_LLM__PROVIDER picks one class below, and only that
class's fields are accepted. A wrong combination stops the app at startup, not on first use.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseLLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    timeout_seconds: PositiveFloat = 120.0
    max_tokens: PositiveInt = 4096
    # Not every server accepts this field; None leaves it out of the request.
    reasoning_effort: str | None = None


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
    """Separate from Settings so that migrations can run without any LLM configured."""

    model_config = SettingsConfigDict(env_prefix="DOCQA_DB_", env_file=".env", extra="ignore")

    url: SecretStr
    pool_size: PositiveInt = 5


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCQA_", env_nested_delimiter="__", env_file=".env", extra="ignore"
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True
    llm: LLMSettings
