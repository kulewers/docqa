"""Checks the behaviour the product depends on, against the configured LLM server."""

import pytest
from pydantic import BaseModel

from docqa.config import Settings
from docqa.llm.base import Message
from docqa.main import build_http_client, build_llm

pytestmark = pytest.mark.live

SYSTEM = (
    "Answer only from the numbered passages and cite the passage numbers you used. "
    "If the passages do not contain the answer, set answerable to false and leave citations empty."
)
PASSAGES = "[1] The X200 pump ships with a 24 month warranty.\n[2] The X200 pump weighs 14 kg."


class GroundedReply(BaseModel):
    answerable: bool
    answer: str
    citations: list[int]


async def ask(question: str) -> GroundedReply:
    settings = Settings()
    async with build_http_client(settings) as http:
        return await build_llm(settings, http).generate(
            [
                Message(role="system", content=SYSTEM),
                Message(role="user", content=f"{PASSAGES}\n\nQuestion: {question}"),
            ],
            GroundedReply,
        )


async def test_answers_and_cites_the_right_passage() -> None:
    reply = await ask("How long is the warranty?")
    assert reply.answerable
    assert "24" in reply.answer
    assert reply.citations == [1]


async def test_admits_when_the_passages_have_no_answer() -> None:
    reply = await ask("Who is the CEO of the company?")
    assert not reply.answerable
    assert reply.citations == []
