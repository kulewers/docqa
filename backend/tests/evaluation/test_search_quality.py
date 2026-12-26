"""Guards the quality of search. Needs Docker and the embedding model, but no LLM."""

from collections.abc import AsyncIterator

import pytest

from docqa.config import ChunkingSettings
from docqa.ingestion.chunking import SentenceChunker
from docqa.ingestion.parsing import default_parsers, detect_media_type
from evaluation.documents import DOCUMENTS
from evaluation.pipeline import Pipeline, open_pipeline
from evaluation.questions import Kind, load_questions

pytestmark = pytest.mark.evaluation


@pytest.fixture
async def pipeline() -> AsyncIterator[Pipeline]:
    async with open_pipeline() as opened:
        yield opened


def test_every_question_has_its_evidence_in_one_passage() -> None:
    chunker = SentenceChunker(ChunkingSettings())
    chunks = {}
    for source in DOCUMENTS:
        content = source.load()
        media_type = detect_media_type(source.filename, content)
        chunks[source.name] = chunker.chunk(default_parsers().parse(media_type, content))
    for question in load_questions():
        for quote in question.evidence:
            alone = question.model_copy(update={"evidence": [quote]})
            assert any(alone.is_evidence(c.text, c.heading) for c in chunks[question.document]), (
                question.id,
                quote,
            )


async def test_hybrid_search_finds_the_right_passage(pipeline: Pipeline) -> None:
    asked = [q for q in load_questions() if q.answerable and q.kind is not Kind.FOLLOWUP]
    positions = await pipeline.find(pipeline.retrievers["hybrid"], asked, limit=6)
    missed = [q.id for q, p in zip(asked, positions, strict=True) if p is None]
    assert len(missed) <= 1, missed  # One was missing when this was written.
