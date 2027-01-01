"""The chunks and their vectors on disk, searched exactly."""

from pathlib import Path

import numpy as np
from pydantic import BaseModel

from br_tax_rag.chunking import Chunk
from br_tax_rag.data import read_json
from br_tax_rag.embed import Embedder, Vectors

_VECTORS = "vectors.npy"
_CHUNKS = "chunks.json"


class InvalidIndex(ValueError):
    pass


class _Stored(BaseModel):
    embedder: str
    chunks: list[Chunk]


class Index:
    def __init__(self, embedder: str, chunks: list[Chunk], vectors: Vectors) -> None:
        if not chunks:
            raise InvalidIndex("no chunks to index")
        if len(chunks) != len(vectors):
            raise InvalidIndex(f"{len(vectors)} vectors for {len(chunks)} chunks")
        self.embedder, self.chunks, self._vectors = embedder, chunks, vectors

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "Index":
        return cls(embedder.name, chunks, embedder.encode([c.text for c in chunks]))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / _VECTORS, self._vectors)
        stored = _Stored(embedder=self.embedder, chunks=self.chunks)
        (directory / _CHUNKS).write_text(stored.model_dump_json(), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "Index":
        if not (directory / _CHUNKS).exists() or not (directory / _VECTORS).exists():
            raise InvalidIndex(f"no index in {directory}: run `br-tax-rag index`")
        stored = read_json(directory / _CHUNKS, _Stored)
        return cls(stored.embedder, stored.chunks, np.load(directory / _VECTORS))

    def rank(self, query: Vectors) -> list[tuple[int, float]]:
        """(position, similarity) of every chunk, most similar first."""
        scores = self._vectors @ query
        order = np.argsort(-scores, kind="stable")
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: Vectors) -> list[tuple[Chunk, float]]:
        """Every chunk, most similar first."""
        return [(self.chunks[i], score) for i, score in self.rank(query)]
