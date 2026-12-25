from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from docqa.llm.base import LLMClient

router = APIRouter(tags=["health"])


class Liveness(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    status: Literal["ok", "degraded"]
    llm: Literal["up", "down"]


@router.get("/healthz")
async def healthz() -> Liveness:
    """Is the process alive? Checks no dependency, so an outage elsewhere never restarts us."""
    return Liveness()


@router.get("/readyz")
async def readyz(request: Request) -> Readiness:
    """Can we serve traffic? Without the LLM we still can, but without generated answers."""
    llm: LLMClient = request.app.state.llm
    if await llm.is_available():
        return Readiness(status="ok", llm="up")
    return Readiness(status="degraded", llm="down")
