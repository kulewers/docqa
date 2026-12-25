"""What the application needs from an LLM. Nothing outside this package knows the vendor."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import Literal

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(Exception):
    """Base class for every LLM failure."""


class LLMUnavailableError(LLMError):
    """The server is overloaded or failing. Retrying may help."""


class LLMUnreachableError(LLMUnavailableError):
    """No connection could be made, so the server never saw the request."""


class LLMTimeoutError(LLMUnavailableError):
    """The server accepted the request but took too long."""


class LLMResponseError(LLMError):
    """The server replied, but not with something we can use."""


class LLMClient(ABC):
    @abstractmethod
    async def generate[T: BaseModel](self, messages: list[Message], output: type[T]) -> T:
        """Return a reply that has been validated against the `output` model."""

    @abstractmethod
    def stream[H: BaseModel](
        self, messages: list[Message], head: type[H]
    ) -> AsyncGenerator[H | str]:
        """Return a validated `head` first, then a text in pieces while the model writes it.

        The model is asked for the fields of `head` plus a string called `text`. An LLMError can
        still be raised after some text: the reply is complete only when the iteration ends. Close
        the generator (`contextlib.aclosing`) when stopping early, so that the model stops too.
        """

    @abstractmethod
    async def is_available(self) -> bool: ...

    @abstractmethod
    async def aclose(self) -> None: ...
