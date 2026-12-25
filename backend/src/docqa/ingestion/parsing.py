"""Turns uploaded bytes into passages of text that remember their page or heading."""

import io
import re
from abc import ABC, abstractmethod
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from docqa.ingestion.passages import Passage

PDF = "application/pdf"
MARKDOWN = "text/markdown"


class UnsupportedFileError(Exception):
    pass


class DocumentParseError(Exception):
    """The file cannot be read, now or later. The message is shown to the user."""


def detect_media_type(filename: str, content: bytes) -> str:
    """Decide from the content where possible, because names and browser headers can be wrong."""
    if content.startswith(b"%PDF-"):
        return PDF
    if PurePath(filename).suffix.lower() in {".md", ".markdown"} and b"\x00" not in content:
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            return MARKDOWN
    raise UnsupportedFileError


class DocumentParser(ABC):
    empty_message = "The file contains no text."
    max_chars = 5_000_000  # About 2,000 pages. Keeps one file from using up a worker's memory.

    def parse(self, content: bytes) -> list[Passage]:
        passages = [passage for passage in self._read(content) if passage.text.strip()]
        if not passages:
            raise DocumentParseError(self.empty_message)
        if sum(len(passage.text) for passage in passages) > self.max_chars:
            raise DocumentParseError("The file contains too much text.")
        return passages

    @abstractmethod
    def _read(self, content: bytes) -> list[Passage]: ...


class PdfParser(DocumentParser):
    """One passage per page."""

    empty_message = "No text found. Scanned PDFs are not supported yet."

    def _read(self, content: bytes) -> list[Passage]:
        try:
            reader = PdfReader(io.BytesIO(content))
            # Some PDFs are encrypted with an empty password and open without asking for one.
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentParseError("The PDF is protected by a password.")
            return [
                Passage(text=self._clean(page.extract_text()), page_number=number)
                for number, page in enumerate(reader.pages, start=1)
            ]
        except PyPdfError as exc:
            raise DocumentParseError("The PDF is damaged and cannot be read.") from exc

    @staticmethod
    def _clean(text: str) -> str:
        # Broken fonts produce characters that PostgreSQL cannot store.
        return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")


class MarkdownParser(DocumentParser):
    """One passage per section, labelled with its path of headings, such as "Setup > Linux"."""

    _heading = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*))?$")
    _fence = re.compile(r" {0,3}(`{3,}|~{3,})(.*)$")

    def _read(self, content: bytes) -> list[Passage]:
        passages: list[Passage] = []
        path: list[tuple[int, str]] = []
        lines: list[str] = []
        fence: str | None = None

        def close_section() -> None:
            heading = " > ".join(title for _, title in path if title) or None
            passages.append(Passage(text="\n".join(lines).strip(), heading=heading))
            lines.clear()

        for line in content.decode("utf-8-sig").splitlines():
            # A line starting with # inside a code block is a comment, not a heading.
            if match := self._fence.match(line):
                marker, rest = match.groups()
                if fence is None:
                    fence = marker
                elif marker.startswith(fence) and not rest.strip():
                    fence = None
            elif fence is None and (match := self._heading.match(line)):
                close_section()
                level = len(match[1])
                path = [(depth, title) for depth, title in path if depth < level]
                path.append((level, self._title(match[2] or "")))
                continue
            lines.append(line)
        close_section()
        return passages

    @staticmethod
    def _title(raw: str) -> str:
        """Headings may be closed with extra marks, as in "## Setup ##"."""
        title = raw.strip()
        without_marks = title.rstrip("#")
        if not without_marks or without_marks[-1].isspace():
            return without_marks.rstrip()
        return title  # Keeps names such as "C#".


class ParserRegistry:
    def __init__(self, parsers: dict[str, DocumentParser]) -> None:
        self._parsers = parsers

    def parse(self, media_type: str, content: bytes) -> list[Passage]:
        return self._parsers[media_type].parse(content)


def default_parsers() -> ParserRegistry:
    return ParserRegistry({PDF: PdfParser(), MARKDOWN: MarkdownParser()})
