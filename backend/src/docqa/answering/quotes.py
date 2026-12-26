"""Checks that a quote really comes from a passage.

A passage number alone proves little: a model can name any number. An exact quote proves that the
words exist, and shows the reader where to look.
"""

import re
import unicodedata

# Models often write these the simple way, although the source did not.
_PUNCTUATION = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)
_WORD_BREAK = re.compile(r"-[^\S\n]*\n\s*")
_SPACE = re.compile(r"\s+")
# Models add these around a quote, for example to complete the row of a table.
_EDGES = " \t\r\n|*_`\"'."

# Shorter ones, such as "a", would be found in any passage.
MIN_CHARS = 3


def contains_quote(passage: str, quote: str) -> bool:
    """Ignores layout, capitals and typographic characters. Every word and number must match."""
    # Passages are sent as JSON, where a line break is written as \\n. Some models copy just that.
    passage, quote = (text.replace("\\n", "\n") for text in (passage, quote))
    quote = quote.translate(_PUNCTUATION).strip(_EDGES)
    if len(_plain(quote)) < MIN_CHARS:
        return False
    # PDF text breaks words at the end of a line, and a model may or may not repair them.
    return _plain(quote) in _plain(passage) or _joined(quote) in _joined(passage)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_PUNCTUATION).casefold()
    return _SPACE.sub("", text)


def _joined(text: str) -> str:
    return _plain(_WORD_BREAK.sub("", text))
