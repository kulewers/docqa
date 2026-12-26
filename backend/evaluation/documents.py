"""The documents that the questions are about.

They are downloaded instead of stored here: their text may be shared, but some contain photographs
with other owners. Addresses and checksums are pinned, so everyone measures with the same files.
"""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FOLDER = Path(__file__).parents[1] / "data" / "evaluation"


@dataclass(frozen=True)
class SourceDocument:
    name: str
    filename: str
    url: str
    sha256: str
    license: str

    def load(self) -> bytes:
        """Read the file, and download it first if necessary."""
        path = FOLDER / self.filename
        if not path.exists():
            # Some public servers refuse requests that do not look like a browser.
            request = urllib.request.Request(self.url, headers={"User-Agent": "Mozilla/5.0"})  # noqa: S310
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                content: bytes = response.read()
            self._check(content)
            FOLDER.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        content = path.read_bytes()
        self._check(content)
        return content

    def _check(self, content: bytes) -> None:
        if hashlib.sha256(content).hexdigest() != self.sha256:
            raise SystemExit(f"{self.filename} is not the expected file. Source: {self.url}")


DOCUMENTS = [
    SourceDocument(
        name="radon",
        filename="radon-guide.pdf",
        url="https://www.epa.gov/sites/default/files/2016-12/documents/2016_a_citizens_guide_to_radon.pdf",
        sha256="debdf8202700bad456c44a68d9055cfa787b72f1ee064d3b67614f3efe0c9492",
        license="Text by the US government, public domain",
    ),
    SourceDocument(
        name="energy",
        filename="energy-saver-guide.pdf",
        url="https://www.energy.gov/sites/default/files/2022-08/energy-saver-guide-2022.pdf",
        sha256="416398e39c65d91687a287c6f82a8f63723a5f4e5027702f5d144ccbf1d1f504",
        license="Text by the US government, public domain",
    ),
    SourceDocument(
        name="wled",
        filename="wled-faq.md",
        url="https://raw.githubusercontent.com/wled/WLED-Docs/c61cf2576a6e230f9dfcdc5d8c52c3c6e91c400c/docs/basics/faq.md",
        sha256="48b7e8eee1302b389a433120dedeb0f0968e3aef7ddc65c24a18b236876b040c",
        license="MIT",
    ),
    SourceDocument(
        name="markdownlint",
        filename="markdownlint-rules.md",
        url="https://raw.githubusercontent.com/DavidAnson/markdownlint/92992da11c2da77f8c4261378563098f3dc77f80/doc/Rules.md",
        sha256="268995fa33545d0e242ec5fe0f60eea375862861feb7697b378eac9a4bac39aa",
        license="MIT",
    ),
]
