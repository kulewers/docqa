import time

import pytest

from docqa.answering.quotes import contains_quote

PASSAGE = (
    "The \u201cX200\u201d weighs\n14 kg \u2013 without packaging. Regular main-\ntenance is needed."
)


@pytest.mark.parametrize(
    "quote",
    [
        "weighs 14 kg",
        "THE X200".replace("X200", '"x200"'),
        "14 kg - without packaging",
        "Regular maintenance is needed",
        "Regular main-\ntenance",
        "  14\tkg ",
        'X200" weighs\\n14 kg',
        "| 14 kg |",
        "'without packaging.'",
    ],
)
def test_layout_and_typography_do_not_matter(quote: str) -> None:
    assert contains_quote(PASSAGE, quote)


@pytest.mark.parametrize(
    "quote", ["weighs 15 kg", "|||", "|a|", "weighs 1.4 kg", "X200 is 14 kg", "a", "", " "]
)
def test_other_words_and_numbers_are_refused(quote: str) -> None:
    assert not contains_quote(PASSAGE, quote)


def test_odd_input_is_not_slow() -> None:
    start = time.perf_counter()
    for text in ("- " * 100_000, "-" + " " * 200_000, "-\n" * 100_000):
        assert not contains_quote(text, "no such quote")
    assert time.perf_counter() - start < 2
