"""Uses the real embedding model. See the README for how to download it."""

import math

import pytest

from docqa.config import EmbeddingSettings
from docqa.embeddings.base import DIMENSIONS, Vector
from docqa.embeddings.onnx import OnnxEmbedder

pytestmark = pytest.mark.model

PASSAGES = [
    "The pump weighs 14 kg.",
    "The warranty covers all parts for 24 months.",
    "Clean the filter with warm water every week.",
    "Our office is closed on public holidays.",
]


@pytest.fixture(scope="module")
def embedder() -> OnnxEmbedder:
    return OnnxEmbedder(EmbeddingSettings())


def similarity(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_vectors_have_the_right_size_and_length(embedder: OnnxEmbedder) -> None:
    for vector in await embedder.embed_passages(PASSAGES):
        assert len(vector) == DIMENSIONS
        assert math.hypot(*vector) == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize(
    ("question", "best"),
    [
        ("How heavy is it?", 0),
        ("What happens if it breaks after a year?", 1),
        ("How do I maintain the device?", 2),
        ("Can I visit you at Christmas?", 3),
    ],
)
async def test_questions_find_answers_that_share_no_keywords(
    embedder: OnnxEmbedder, question: str, best: int
) -> None:
    query = await embedder.embed_query(question)
    scores = [similarity(query, vector) for vector in await embedder.embed_passages(PASSAGES)]
    assert scores.index(max(scores)) == best


async def test_other_texts_in_the_batch_do_not_change_a_vector(embedder: OnnxEmbedder) -> None:
    texts = ["short", "a much longer text " * 60, *PASSAGES]
    together = await embedder.embed_passages(texts)
    for text, vector in zip(texts, together, strict=True):
        [alone] = await embedder.embed_passages([text])
        assert similarity(alone, vector) == pytest.approx(1, abs=1e-4)


async def test_no_texts_give_no_vectors(embedder: OnnxEmbedder) -> None:
    assert await embedder.embed_passages([]) == []
