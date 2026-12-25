"""One class per way of hosting the model. They differ in how they treat failure."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any, assert_never

import httpx

from docqa.config import (
    HostedLLMSettings,
    LLMSettings,
    SelfHostedLLMSettings,
    TunnelLLMSettings,
)
from docqa.llm.base import (
    LLMClient,
    LLMTimeoutError,
    LLMUnavailableError,
    LLMUnreachableError,
)
from docqa.llm.openai_compatible import OpenAICompatibleClient, build_http_client


class SelfHostedLLM(OpenAICompatibleClient):
    """Local Basalt or our own GPU server: nearby and under our control, so no extra policy."""


class TunnelLLM(OpenAICompatibleClient):
    """A home PC behind a tunnel: protect its single GPU, and give up fast when it is off."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        settings: TunnelLLMSettings,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(http, settings)
        self._slots = asyncio.Semaphore(settings.max_concurrency)
        self._cooldown_seconds = settings.cooldown_seconds
        self._clock = clock
        self._closed_until = 0.0

    def _slot(self) -> AbstractAsyncContextManager[None]:
        return self._slots

    async def _send(self, payload: dict[str, Any]) -> httpx.Response:
        # Checked after waiting for a slot, because the PC may have gone away meanwhile.
        if self._clock() < self._closed_until:
            raise LLMUnreachableError("The LLM was unreachable moments ago; not retrying yet")
        try:
            return await super()._send(payload)
        except LLMUnreachableError:
            self._closed_until = self._clock() + self._cooldown_seconds
            raise


class HostedLLM(OpenAICompatibleClient):
    """A commercial API: rate limits and brief errors are normal, so retry with backoff."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        settings: HostedLLMSettings,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(http, settings)
        self._max_attempts = settings.max_attempts
        self._sleep = sleep

    async def _send(self, payload: dict[str, Any]) -> httpx.Response:
        for attempt in range(1, self._max_attempts):
            try:
                return await super()._send(payload)
            except LLMTimeoutError:
                # The user already waited the full timeout, and we may be billed for the attempt.
                raise
            except LLMUnavailableError:
                await self._sleep(0.5 * 2 ** (attempt - 1))
        return await super()._send(payload)


def create_llm(settings: LLMSettings) -> LLMClient:
    """The only place that maps configuration to a class."""
    match settings:
        case SelfHostedLLMSettings():
            return SelfHostedLLM(
                build_http_client(
                    settings.base_url, settings.api_key, timeout=settings.timeout_seconds
                ),
                settings,
            )
        case TunnelLLMSettings():
            return TunnelLLM(
                build_http_client(
                    settings.base_url,
                    settings.api_key,
                    timeout=settings.timeout_seconds,
                    connect_timeout=settings.connect_timeout_seconds,
                ),
                settings,
            )
        case HostedLLMSettings():
            return HostedLLM(
                build_http_client(
                    settings.base_url, settings.api_key, timeout=settings.timeout_seconds
                ),
                settings,
            )
        case _:
            assert_never(settings)
