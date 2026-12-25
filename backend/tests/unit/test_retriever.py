import uuid
from collections.abc import Sequence

import pytest

from docqa.retrieval.retriever import HybridRetriever, Retriever
from docqa.retrieval.search import SearchHit
from tests.fakes import FakeRetriever

OWNER = uuid.uuid4()


def make_hit(name: str, score: float = 0.9) -> SearchHit:
    return SearchHit(
        chunk_id=uuid.uuid5(OWNER, name),
        document_id=uuid.uuid4(),
        filename="manual.pdf",
        content=name,
        page_number=None,
        heading=None,
        score=score,
    )


def ranking(names: str, score: float = 0.9) -> FakeRetriever:
    retriever = FakeRetriever()
    retriever.hits = [make_hit(name, score) for name in names]
    return retriever


async def merge(*retrievers: Retriever, limit: int = 10) -> str:
    hits: Sequence[SearchHit] = await HybridRetriever(*retrievers).retrieve(OWNER, "q", limit)
    return "".join(hit.content for hit in hits)


async def test_good_in_both_beats_best_in_one() -> None:
    assert await merge(ranking("abc"), ranking("xby")) == "baxcy"


async def test_scores_with_different_scales_do_not_matter() -> None:
    assert await merge(ranking("ab", score=0.1), ranking("cb", score=99)) == "bac"


async def test_one_empty_ranking_leaves_the_other_unchanged() -> None:
    assert await merge(ranking("abc"), ranking("")) == "abc"
    assert await merge(ranking(""), ranking("")) == ""


async def test_looks_further_than_the_limit() -> None:
    vectors, keywords = ranking("abcz"), ranking("xyz")
    assert await merge(vectors, keywords, limit=1) == "z"
    assert vectors.calls == keywords.calls == [(OWNER, "q", 30)]


async def test_the_score_is_the_sum_of_both_positions() -> None:
    [hit] = await HybridRetriever(ranking("a"), ranking("a")).retrieve(OWNER, "q", 1)
    assert hit.score == pytest.approx(2 / 61)
