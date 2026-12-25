import random
import time
import uuid

import pytest

from docqa.config import ChunkingSettings
from docqa.db.models import Document, DocumentStatus
from docqa.ingestion.chunking import SentenceChunker
from docqa.ingestion.parsing import (
    MARKDOWN,
    PDF,
    DocumentParseError,
    MarkdownParser,
    PdfParser,
    default_parsers,
)
from docqa.ingestion.passages import Passage
from docqa.ingestion.service import MAX_ATTEMPTS, DocumentProcessor
from tests.fakes import Fakes
from tests.files import make_pdf

# --- Parsing ---


def test_pdf_passages_know_their_page() -> None:
    passages = PdfParser().parse(make_pdf("The pump weighs 14 kg.", "", "Warranty: 24 months."))
    assert [(p.page_number, p.text.strip()) for p in passages] == [
        (1, "The pump weighs 14 kg."),
        (3, "Warranty: 24 months."),
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (make_pdf(""), "Scanned"),
        (make_pdf("Secret", password="hunter2"), "password"),
        (b"%PDF-1.7 and then nonsense", "damaged"),
    ],
)
def test_unreadable_pdfs_explain_why(content: bytes, message: str) -> None:
    with pytest.raises(DocumentParseError, match=message):
        PdfParser().parse(content)


def test_markdown_passages_know_their_heading_path() -> None:
    source = b"""Intro
# Setup
## Linux
Run it.
```sh
# a comment, not a heading
```
## Windows ##
Click it.
# C#
Enjoy."""
    assert MarkdownParser().parse(source) == [
        Passage("Intro"),
        Passage("Run it.\n```sh\n# a comment, not a heading\n```", heading="Setup > Linux"),
        Passage("Click it.", heading="Setup > Windows"),
        Passage("Enjoy.", heading="C#"),
    ]


def test_markdown_without_text_is_refused() -> None:
    with pytest.raises(DocumentParseError):
        MarkdownParser().parse(b"# Only a heading")


# --- Chunking ---


def split(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    chunker = SentenceChunker(ChunkingSettings(max_chars=max_chars, overlap_chars=overlap_chars))
    return [passage.text for passage in chunker.chunk([Passage(text)])]


def test_chunks_end_at_sentences_and_overlap() -> None:
    text = "One is here. Two is here. Three is here. Four is here."
    assert split(text, max_chars=30, overlap_chars=15) == [
        "One is here. Two is here.",
        "Two is here. Three is here.",
        "Three is here. Four is here.",
    ]


def test_chunks_keep_their_source() -> None:
    chunker = SentenceChunker(ChunkingSettings(max_chars=20, overlap_chars=0))
    chunks = chunker.chunk([Passage("First one. Second one.", page_number=7), Passage("Third.")])
    assert [(c.text, c.page_number) for c in chunks] == [
        ("First one.", 7),
        ("Second one.", 7),
        ("Third.", None),
    ]


def test_chunking_rules_hold_for_random_text() -> None:
    rng = random.Random(42)  # noqa: S311
    for _ in range(500):
        # Every letter occurs once, so a chunk's position in the text is never ambiguous.
        text = "".join(
            chr(0x4E00 + i) if rng.random() < 0.7 else rng.choice(".!? \n")
            for i in range(rng.randint(1, 400))
        )
        max_chars = rng.randint(2, 80)
        chunks = split(text, max_chars, rng.randrange(max_chars))
        letters = [c for c in text if c.isalpha()]

        assert all(len(chunk) <= max_chars and chunk in text for chunk in chunks)
        assert set(letters) == {c for chunk in chunks for c in chunk if c.isalpha()}
        starts = [text.index(c) for chunk in chunks if (c := next(filter(str.isalpha, chunk), ""))]
        assert starts == sorted(starts)


@pytest.mark.parametrize("filler", [" ", "\n", "a", "a ", ". ", "#"])
def test_odd_files_do_not_take_long(filler: str) -> None:
    started = time.perf_counter()
    source = "# Title " + filler * (400_000 // len(filler)) + " end"
    SentenceChunker(ChunkingSettings()).chunk(MarkdownParser().parse((source + "\nx").encode()))
    split(source, max_chars=1200, overlap_chars=200)
    assert time.perf_counter() - started < 5


def test_too_much_text_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MarkdownParser, "max_chars", 10)
    with pytest.raises(DocumentParseError, match="too much"):
        MarkdownParser().parse(b"More than ten characters")


def test_overlap_must_be_smaller_than_a_chunk() -> None:
    with pytest.raises(ValueError, match="smaller"):
        ChunkingSettings(max_chars=100, overlap_chars=100)


# --- Processing ---


async def queue_document(fakes: Fakes, content: bytes, media_type: str) -> Document:
    document = Document(
        id=uuid.uuid4(),
        owner_id=uuid.uuid4(),
        filename="file",
        media_type=media_type,
        sha256="hash",
        status=DocumentStatus.PENDING,
    )
    await fakes.documents.add(document)
    await fakes.storage.save(document.id, content)
    return document


def make_processor(fakes: Fakes) -> DocumentProcessor:
    return DocumentProcessor(
        fakes.documents,
        fakes.storage,
        default_parsers(),
        SentenceChunker(ChunkingSettings()),
        fakes.embedder,
    )


async def test_processing_stores_the_chunks() -> None:
    fakes = Fakes()
    document = await queue_document(fakes, b"# Pump\nIt weighs 14 kg.", MARKDOWN)
    await make_processor(fakes).process(document.id)
    assert document.status == DocumentStatus.READY
    chunks = fakes.documents.chunks[document.id]
    assert [(c.ordinal, c.heading, c.content) for c in chunks] == [(0, "Pump", "It weighs 14 kg.")]
    # The heading helps search, but is not part of the text that gets quoted.
    assert fakes.embedder.texts == ["Pump\nIt weighs 14 kg."]
    assert document.embedding_model == "fake-model"


async def test_an_unreadable_file_fails_with_a_reason() -> None:
    fakes = Fakes()
    document = await queue_document(fakes, make_pdf(""), PDF)
    await make_processor(fakes).process(document.id)
    assert document.status == DocumentStatus.FAILED
    assert "Scanned" in (document.error or "")


async def test_a_document_that_keeps_crashing_is_given_up() -> None:
    fakes = Fakes()
    document = await queue_document(fakes, b"text", MARKDOWN)
    fakes.storage.files.clear()  # Loading now raises an unexpected error.
    processor = make_processor(fakes)
    for _ in range(MAX_ATTEMPTS):
        with pytest.raises(KeyError):
            await processor.process(document.id)
    await processor.process(document.id)
    assert document.status == DocumentStatus.FAILED


async def test_deleted_documents_are_skipped() -> None:
    await make_processor(Fakes()).process(uuid.uuid4())
