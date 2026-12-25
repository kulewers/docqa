import asyncio
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel

from docqa.api.dependencies import DatabaseDep, LLMDep

router = APIRouter(tags=["health"])


class Liveness(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    database: Literal["up", "down"]
    llm: Literal["up", "down"]


@router.get("/healthz")
async def healthz() -> Liveness:
    """Is the process alive? Checks no dependency, so an outage elsewhere never restarts us."""
    return Liveness()


@router.get("/readyz", responses={503: {"model": Readiness}})
async def readyz(response: Response, database: DatabaseDep, llm: LLMDep) -> Readiness:
    """Can we serve traffic? Nothing works without the database; most things do without the LLM."""
    database_up, llm_up = await asyncio.gather(database.is_available(), llm.is_available())
    if not database_up:
        response.status_code = 503
    return Readiness(
        status="unavailable" if not database_up else "ok" if llm_up else "degraded",
        database="up" if database_up else "down",
        llm="up" if llm_up else "down",
    )
