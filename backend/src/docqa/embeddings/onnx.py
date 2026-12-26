"""Runs bge-small-en-v1.5 on the CPU with ONNX Runtime, without PyTorch.

This is what an embedding library does for you: tokenize, run the network, keep one vector per
text, and scale it to length 1.
"""

import asyncio
from collections.abc import Sequence

import numpy as np
import onnxruntime
import structlog
from tokenizers import Padding, Tokenizer, Truncation

from docqa.config import EmbeddingSettings
from docqa.embeddings.base import Embedder, Vector
from docqa.telemetry import span

log = structlog.get_logger()

# This model was trained with an instruction in front of questions, but not of passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512
MODEL = "bge-small-en-v1.5"


class OnnxEmbedder(Embedder):
    def __init__(self, settings: EmbeddingSettings) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = settings.threads
        self._session = onnxruntime.InferenceSession(
            settings.model_dir / "model.onnx", options, providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(settings.model_dir / "tokenizer.json")
        tokenizer.truncation = Truncation(max_length=MAX_TOKENS)
        tokenizer.padding = Padding()
        self._tokenizer = tokenizer.compile()
        self._batch_size = settings.batch_size

    @property
    def model(self) -> str:
        return MODEL

    async def embed_query(self, text: str) -> Vector:
        [vector] = await self.embed_passages([QUERY_PREFIX + text])
        return vector

    async def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        # Texts in a batch are padded to the longest one, so batching by length saves work.
        by_length = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        vectors: dict[int, Vector] = {}
        for start in range(0, len(texts), self._batch_size):
            batch = by_length[start : start + self._batch_size]
            # A thread keeps the server responsive while the network runs.
            with span("embed", texts=len(batch)):
                result = await asyncio.to_thread(self._run, [texts[index] for index in batch])
            vectors.update(zip(batch, result, strict=True))
        return [vectors[index] for index in range(len(texts))]

    def _run(self, texts: list[str]) -> list[Vector]:
        encodings = self._tokenizer.encode_batch(texts)
        # The end of such a text is probably cut off, so search cannot find it by its meaning.
        full = sum(1 for encoding in encodings if sum(encoding.attention_mask) == MAX_TOKENS)
        if full:
            log.warning("texts_at_token_limit", texts=full, max_tokens=MAX_TOKENS)
        [hidden, *_] = self._session.run(
            None,
            {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
            },
        )
        # The model puts the meaning of the whole text into its first token.
        first = hidden[:, 0]
        normalized = first / np.linalg.norm(first, axis=1, keepdims=True)
        vectors: list[Vector] = normalized.tolist()
        return vectors
