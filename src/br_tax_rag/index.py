"""The chunks and their vectors on disk, searched exactly."""

from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from br_tax_rag.chunking import Chunk
from br_tax_rag.data import read_json
from br_tax_rag.embed import Embedder, Vectors
from br_tax_rag.provenance import file_sha256

_VECTORS = "vectors.npy"
_CHUNKS = "chunks.json"


class InvalidIndex(ValueError):
    pass


class _Stored(BaseModel):
    embedder: str
    chunks: list[Chunk]
    # Saved only when set, so that an index of v1 stays as it was.
    chunking: str | None = Field(default=None, exclude_if=lambda v: v is None)


class Index:
    def __init__(
        self,
        embedder: str,
        chunks: list[Chunk],
        vectors: Vectors,
        chunking: str | None = None,
        sha256: str | None = None,
    ) -> None:
        if not chunks:
            raise InvalidIndex("no chunks to index")
        if len(chunks) != len(vectors):
            raise InvalidIndex(f"{len(vectors)} vectors for {len(chunks)} chunks")
        self.embedder, self.chunks, self._vectors = embedder, chunks, vectors
        self.chunking = chunking
        self.sha256 = sha256  # of the chunk file it was loaded from

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, chunking: str | None = None) -> "Index":
        return cls(embedder.name, chunks, embedder.encode([c.text for c in chunks]), chunking)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / _VECTORS, self._vectors)
        stored = _Stored(embedder=self.embedder, chunks=self.chunks, chunking=self.chunking)
        (directory / _CHUNKS).write_text(stored.model_dump_json(), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "Index":
        if not (directory / _CHUNKS).exists() or not (directory / _VECTORS).exists():
            raise InvalidIndex(f"no index in {directory}: run `br-tax-rag index`")
        stored = read_json(directory / _CHUNKS, _Stored)
        vectors = np.load(directory / _VECTORS)
        digest = file_sha256(directory / _CHUNKS)
        return cls(stored.embedder, stored.chunks, vectors, stored.chunking, digest)

    def without(self, doc_ids: set[str]) -> "Index":
        """As if those documents had never been indexed."""
        kept = [i for i, chunk in enumerate(self.chunks) if chunk.doc_id not in doc_ids]
        chunks = [self.chunks[i] for i in kept]
        return Index(self.embedder, chunks, self._vectors[kept], self.chunking, self.sha256)

    def rank(self, query: Vectors) -> list[tuple[int, float]]:
        """(position, similarity) of every chunk, most similar first."""
        scores = self._vectors @ query
        order = np.argsort(-scores, kind="stable")
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: Vectors) -> list[tuple[Chunk, float]]:
        """Every chunk, most similar first."""
        return [(self.chunks[i], score) for i, score in self.rank(query)]
