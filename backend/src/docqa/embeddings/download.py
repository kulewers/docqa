"""Downloads the embedding model. Usage: python download.py TARGET_DIRECTORY

Uses only the standard library, so the Docker build can run this file by itself and keep the
result cached. The revision and checksums are pinned: the model can never change unnoticed.
"""

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

BASE_URL = (
    "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
FILES = {
    "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for source, checksum in FILES.items():
        path = target / Path(source).name
        if path.exists() and sha256(path) == checksum:
            continue
        partial = path.with_suffix(".part")
        with (
            urllib.request.urlopen(f"{BASE_URL}/{source}", timeout=60) as response,  # noqa: S310
            partial.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
        if sha256(partial) != checksum:
            partial.unlink()
            raise SystemExit(f"Wrong checksum for {source}")
        partial.replace(path)


if __name__ == "__main__":
    download(Path(sys.argv[1]))
