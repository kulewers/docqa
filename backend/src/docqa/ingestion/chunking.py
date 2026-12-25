"""Cuts passages into chunks: small enough to search precisely, large enough to make sense."""

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import replace

from docqa.config import ChunkingSettings
from docqa.ingestion.passages import Passage


class Chunker(ABC):
    """Never merges two passages, so every chunk has exactly one page or heading to cite."""

    def chunk(self, passages: Sequence[Passage]) -> list[Passage]:
        return [
            replace(passage, text=text)
            for passage in passages
            for text in self._split(passage.text)
        ]

    @abstractmethod
    def _split(self, text: str) -> list[str]: ...


class SentenceChunker(Chunker):
    """Packs whole sentences up to a size limit, and repeats the last ones in the next chunk.

    The overlap matters when an answer spans two sentences: without it, a cut between them would
    leave neither chunk with the full answer.
    """

    _word = re.compile(r"\S+")

    def __init__(self, settings: ChunkingSettings) -> None:
        self._max = settings.max_chars
        self._overlap = settings.overlap_chars

    def _split(self, text: str) -> list[str]:
        # Working with positions keeps every chunk an exact copy of the source text.
        units = list(self._units(text))
        chunks: list[str] = []
        first = 0
        while first < len(units):
            last = first
            while last + 1 < len(units) and units[last + 1][1] - units[first][0] <= self._max:
                last += 1
            chunks.append(text[units[first][0] : units[last][1]])
            if last + 1 == len(units):
                break
            first = self._next_start(units, first, last)
        return chunks

    def _next_start(self, units: list[tuple[int, int]], first: int, last: int) -> int:
        """Step back from the next new unit, while the overlap and that unit both still fit."""
        start = last + 1
        while (
            start - 1 > first
            and units[last][1] - units[start - 1][0] <= self._overlap
            and units[last + 1][1] - units[start - 1][0] <= self._max
        ):
            start -= 1
        return start

    def _units(self, text: str) -> Iterator[tuple[int, int]]:
        """Group words into sentences. One pass over the text, so odd input cannot make it slow."""
        words = [match.span() for match in self._word.finditer(text)]
        sentence: list[tuple[int, int]] = []
        for index, (start, end) in enumerate(words):
            sentence.append((start, end))
            is_last = index + 1 == len(words)
            if (
                is_last
                or text[end - 1] in ".!?"
                or text.count("\n", end, words[index + 1][0]) >= 2  # A blank line follows.
            ):
                yield from self._fit(sentence)
                sentence = []

    def _fit(self, words: list[tuple[int, int]]) -> Iterator[tuple[int, int]]:
        """Tables and code can be one endless "sentence": use words, and cut words that are huge."""
        if words[-1][1] - words[0][0] <= self._max:
            yield words[0][0], words[-1][1]
            return
        for start, end in words:
            for position in range(start, end, self._max):
                yield position, min(position + self._max, end)
