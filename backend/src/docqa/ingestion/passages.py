from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    """Text plus where it came from. Parsers produce large ones; the chunker cuts them up."""

    text: str
    page_number: int | None = None
    heading: str | None = None
