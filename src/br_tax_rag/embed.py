"""Text to unit vectors."""

import hashlib
import logging
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("br_tax_rag")

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> Vectors:
        """One unit row per text."""
        ...

    def count(self, texts: list[str]) -> list[int]:
        """The tokens of each text, as this model reads it."""
        ...


class FakeEmbedder:
    """For tests: texts are alike when they share words. No model, no network."""

    name = "fake"
    _SIZE = 64

    def encode(self, texts: list[str]) -> Vectors:
        vectors = np.zeros((len(texts), self._SIZE), dtype=np.float32)
        for row, text in zip(vectors, texts, strict=True):
            for word in re.findall(r"\w+", text.lower()):
                row[hashlib.sha256(word.encode()).digest()[0] % self._SIZE] += 1
            norm = np.linalg.norm(row)
            if norm:
                row /= norm
        return vectors

    def count(self, texts: list[str]) -> list[int]:
        return [len(text.split()) for text in texts]


class MissingExtra(RuntimeError):
    pass


class BgeM3:
    """BAAI/bge-m3, dense vectors, run here. Needs the optional `embed` libraries."""

    _REPO = "BAAI/bge-m3"
    _REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
    name = f"{_REPO}@{_REVISION}"
    # The PyTorch weights and the tokenizer: about 2.3 GB. The ONNX copy is left out.
    _FILES = [
        "1_Pooling/config.json",
        "config.json",
        "config_sentence_transformers.json",
        "modules.json",
        "pytorch_model.bin",
        "sentence_bert_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]

    def __init__(self) -> None:
        try:
            import torch
            from huggingface_hub import snapshot_download
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise MissingExtra(f"{error.name} is not installed: uv sync --extra embed") from error
        path = snapshot_download(self._REPO, revision=self._REVISION, allow_patterns=self._FILES)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info("embedder %s on %s", self.name, device)
        self._model = SentenceTransformer(str(Path(path)), device=device)

    def encode(self, texts: list[str]) -> Vectors:
        vectors = self._model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=len(texts) > 100
        )
        return np.asarray(vectors, dtype=np.float32)

    def count(self, texts: list[str]) -> list[int]:
        encoded = self._model.tokenizer(texts, add_special_tokens=False)
        return [len(ids) for ids in encoded["input_ids"]]


def load_embedder(name: str) -> Embedder:
    if name == FakeEmbedder.name:
        return FakeEmbedder()
    if name == BgeM3.name:
        return BgeM3()
    raise ValueError(f"unknown embedder {name!r}")
