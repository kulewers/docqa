"""What a client is told when the LLM fails. The details go to the log only."""

import structlog
from fastapi import Request
from fastapi.responses import JSONResponse

from docqa.llm.base import LLMError, LLMTimeoutError, LLMUnavailableError

log = structlog.get_logger()


def describe_llm_error(error: LLMError) -> tuple[int, str]:
    """Log the error, and return an HTTP status and a message for the user."""
    log.warning("llm_failed", error=type(error).__name__, reason=str(error))
    match error:
        case LLMTimeoutError():
            return 504, "The language model took too long, please try again"
        case LLMUnavailableError():
            return 503, "The language model is unavailable right now, please try again later"
        case _:
            return 502, "The language model gave an unusable reply, please try again"


async def handle_llm_error(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, LLMError)  # noqa: S101 - registered for this class only.
    status, detail = describe_llm_error(error)
    return JSONResponse({"detail": detail}, status)
