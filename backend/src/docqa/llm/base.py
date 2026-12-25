"""What the application needs from an LLM. Nothing outside this package knows the vendor."""

from typing import Literal, Protocol

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(Exception):
    """Base class for every LLM failure."""


class LLMUnavailableError(LLMError):
    """The server could not be reached, timed out, or is overloaded. Retrying may help."""


class LLMResponseError(LLMError):
    """The server replied, but not with something we can use."""


class LLMClient(Protocol):
    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        """Return a reply that has been validated against the `output` model."""
        ...

    async def is_available(self) -> bool: ...
