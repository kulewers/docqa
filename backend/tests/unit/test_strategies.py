import uuid
from collections.abc import Sequence

import pytest

from docqa.answering.prompts import SearchPlan
from docqa.answering.strategies import AgenticSearch, SearchRound, SearchStrategy, SingleSearch
from docqa.config import AnsweringSettings
from docqa.llm.base import LLMResponseError, LLMUnavailableError
from docqa.retrieval.retriever import Retriever
from docqa.retrieval.search import SearchHit
from tests.fakes import FakeLLM

OWNER = uuid.uuid4()


def make_hit(content: str) -> SearchHit:
    return SearchHit(
        chunk_id=uuid.uuid5(OWNER, content),
        document_id=uuid.uuid4(),
        filename="guide.pdf",
        page_number=1,
        heading=None,
        content=content,
        score=0.5,
    )


class Library(Retriever):
    """Returns prepared passages for each query, and remembers what was asked."""

    def __init__(self, shelves: dict[str, list[str]]) -> None:
        self._shelves = shelves
        self.calls: list[tuple[uuid.UUID, str, int]] = []

    async def retrieve(self, owner_id: uuid.UUID, query: str, limit: int) -> Sequence[SearchHit]:
        self.calls.append((owner_id, query, limit))
        return [make_hit(content) for content in self._shelves.get(query, [])][:limit]

    @property
    def queries(self) -> list[str]:
        return [query for _, query, _ in self.calls]


def plan(*queries: str) -> SearchPlan:
    return SearchPlan(missing=list(queries), queries=list(queries))


def agentic(library: Library, llm: FakeLLM, max_rounds: int = 3) -> AgenticSearch:
    settings = AnsweringSettings(
        search="agentic", passages=2, extra_passages=1, max_rounds=max_rounds
    )
    return AgenticSearch(library, llm, settings)


async def run(strategy: SearchStrategy, question: str = "Floor in Sitka?") -> list[SearchRound]:
    return [found async for found in strategy.search(OWNER, question)]


def texts(found: SearchRound) -> list[str]:
    return [hit.content for hit in found.passages]


async def test_single_search_asks_once() -> None:
    library = Library({"Floor in Sitka?": ["a", "b", "c"]})
    rounds = await run(SingleSearch(library, passages=2))
    assert [texts(found) for found in rounds] == [["a", "b"]]
    assert library.queries == ["Floor in Sitka?"]


async def test_a_passage_leads_to_the_next_search() -> None:
    library = Library({"Floor in Sitka?": ["Sitka: zone 5"], "floor zone 5": ["Zone 5: R30"]})
    llm = FakeLLM()
    llm.replies = [plan("floor zone 5"), plan()]
    rounds = await run(agentic(library, llm))
    assert [found.queries for found in rounds] == [["Floor in Sitka?"], ["floor zone 5"]]
    assert texts(rounds[-1]) == ["Sitka: zone 5", "Zone 5: R30"]
    # The second plan is made with the new passage and knows what was already asked.
    assert "Zone 5: R30" in llm.prompts[1]
    assert "floor zone 5" in llm.prompts[1]


async def test_enough_passages_end_the_search() -> None:
    library = Library({"Floor in Sitka?": ["Sitka: R30"]})
    llm = FakeLLM()
    llm.replies = [plan()]
    assert len(await run(agentic(library, llm))) == 1
    assert len(library.calls) == 1


async def test_the_model_cannot_search_without_end() -> None:
    library = Library({"q": ["0"], **{f"q{n}": [str(n)] for n in range(1, 50)}})
    llm = FakeLLM()
    llm.replies = [plan(*(f"q{n}" for n in range(1, 11))), plan("q11"), plan("q12")]
    rounds = await run(agentic(library, llm), "q")
    assert library.queries == ["q", "q1", "q2", "q3", "q11"]
    assert len(rounds) == 3
    assert len(llm.replies) == 1  # The last round needs no plan.


async def test_one_round_never_asks_the_model() -> None:
    llm = FakeLLM()
    assert len(await run(agentic(Library({"q": ["a"]}), llm, max_rounds=1), "q")) == 1
    assert llm.prompts == []


@pytest.mark.parametrize("queries", [("floor  in SITKA?",), ("", "  "), ("\x00",)])
async def test_repeated_and_empty_queries_are_ignored(queries: tuple[str, ...]) -> None:
    library = Library({"Floor in Sitka?": ["a"]})
    llm = FakeLLM()
    llm.replies = [plan(*queries)]
    assert len(await run(agentic(library, llm))) == 1
    assert len(library.calls) == 1


async def test_searching_ends_when_nothing_new_is_found() -> None:
    library = Library({"q": ["a", "b"], "other": ["b"]})
    llm = FakeLLM()
    llm.replies = [plan("other"), plan("never asked")]
    assert len(await run(agentic(library, llm), "q")) == 1
    assert library.queries == ["q", "other"]


async def test_long_queries_are_cut_and_the_owner_never_changes() -> None:
    library = Library({"q": ["a"]})
    llm = FakeLLM()
    llm.replies = [plan("x" * 5000)]
    await run(agentic(library, llm), "q")
    assert [(owner, len(query)) for owner, query, _ in library.calls] == [(OWNER, 1), (OWNER, 200)]


async def test_a_useless_plan_is_no_reason_to_give_up() -> None:
    llm = FakeLLM()
    llm.replies = [LLMResponseError("not JSON")]
    assert [texts(f) for f in await run(agentic(Library({"q": ["a"]}), llm), "q")] == [["a"]]


async def test_an_unavailable_model_is_reported() -> None:
    llm = FakeLLM()
    llm.replies = [LLMUnavailableError("down")]
    with pytest.raises(LLMUnavailableError):
        await run(agentic(Library({"q": ["a"]}), llm), "q")
