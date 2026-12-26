"""Loads the questions, and scores passages and answers without another model."""

import re
import tomllib
from collections.abc import Iterable, Sequence
from enum import StrEnum
from math import sqrt
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from docqa.answering.quotes import contains_quote


class Kind(StrEnum):
    WORDS = "words"
    MEANING = "meaning"
    CODE = "code"
    COMBINED = "combined"
    CHAINED = "chained"
    FOLLOWUP = "followup"
    UNANSWERABLE = "unanswerable"


class Exchange(BaseModel):
    question: str
    answer: str


class Part(BaseModel):
    """One of the things a question asks for, with the quotes that answer it."""

    model_config = ConfigDict(extra="forbid")

    document: str
    evidence: list[str]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: Literal["tune", "check"]
    kind: Kind
    document: str
    question: str
    history: Exchange | None = None
    evidence: list[str] = []
    also: list[Part] = []
    facts: list[str] = []

    @property
    def answerable(self) -> bool:
        return self.kind is not Kind.UNANSWERABLE

    @property
    def parts(self) -> list[Part]:
        return [Part(document=self.document, evidence=self.evidence), *self.also]

    @model_validator(mode="after")
    def fields_must_fit_the_kind(self) -> Self:
        if self.answerable != bool(self.evidence) or self.answerable != bool(self.facts):
            raise ValueError("answerable questions need evidence and facts, others have none")
        if (self.kind is Kind.FOLLOWUP) != (self.history is not None):
            raise ValueError("a followup needs history, and nothing else has it")
        if (self.kind in (Kind.COMBINED, Kind.CHAINED)) != bool(self.also):
            raise ValueError("only combined and chained questions have several parts")
        return self

    def found_at(self, passages: Iterable[tuple[str, str | None]]) -> int | None:
        """How many passages (content, heading) must be read until every part is answered."""
        texts = [f"{heading}\n{content}" if heading else content for content, heading in passages]
        positions = [
            position(any(contains_quote(text, quote) for quote in part.evidence) for text in texts)
            for part in self.parts
        ]
        found = [p for p in positions if p is not None]
        return max(found) if len(found) == len(positions) else None

    def has_facts(self, answer: str) -> bool:
        return all(_contains_fact(answer, fact) for fact in self.facts)


def load_questions() -> list[Question]:
    data = tomllib.loads(Path(__file__).with_name("questions.toml").read_text(encoding="utf-8"))
    return [Question.model_validate(item) for item in data["question"]]


def _contains_fact(answer: str, fact: str) -> bool:
    """Whole words only: "4" is not in "14 kg" or "4.5"."""
    answer = " ".join(answer.casefold().split())
    return any(
        re.search(rf"(?<![\w.]){re.escape(option.casefold())}(?!\w|\.\d)", answer)
        for option in fact.split("|")
    )


def position(relevant: Iterable[bool]) -> int | None:
    """The position of the first relevant passage, counted from 1."""
    return next((index for index, found in enumerate(relevant, start=1) if found), None)


def mean_reciprocal_rank(positions: Sequence[int | None]) -> float:
    """1 if the right passage is always first, 0.5 if it is always second, 0 if it is missing."""
    return sum(1 / p for p in positions if p) / len(positions) if positions else 0.0


def likely_range(successes: int, total: int) -> tuple[float, float]:
    """Wilson's 95% interval: what the true rate may be, given that only `total` were tried."""
    if total == 0:
        return 0.0, 1.0
    z = 1.96
    rate = successes / total
    center = rate + z * z / (2 * total)
    margin = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (center - margin) / scale), min(1.0, (center + margin) / scale)
