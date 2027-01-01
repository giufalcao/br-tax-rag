"""A second look at the first candidates: a model reads the question with each passage."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Protocol

from br_tax_rag.embed import MissingExtra

logger = logging.getLogger("br_tax_rag")

CANDIDATES = 20
# The scores on disk without it in their key were computed with this one.
_FIRST_MAX_LENGTH = 1024


class Reranker(Protocol):
    name: str  # holds the revision of the model
    max_length: int  # tokens of a pair that are read

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One score per text, higher is closer."""
        ...


class FakeReranker:
    """For tests: the share of the question's words found in the text."""

    name = "fake"
    max_length = _FIRST_MAX_LENGTH

    def score(self, query: str, texts: list[str]) -> list[float]:
        wanted = set(query.lower().split())
        return [len(wanted & set(t.lower().split())) / max(len(wanted), 1) for t in texts]


class BgeReranker:
    """BAAI/bge-reranker-v2-m3, run here. Needs the optional `embed` libraries."""

    _REPO = "BAAI/bge-reranker-v2-m3"
    _REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    name = f"{_REPO}@{_REVISION}"
    max_length = _FIRST_MAX_LENGTH
    _FILES = [
        "config.json",
        "model.safetensors",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]

    def __init__(self) -> None:
        try:
            import torch
            from huggingface_hub import snapshot_download
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise MissingExtra(f"{error.name} is not installed: uv sync --extra embed") from error
        path = snapshot_download(self._REPO, revision=self._REVISION, allow_patterns=self._FILES)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info("reranker %s on %s", self.name, device)
        self._model = CrossEncoder(str(Path(path)), device=device, max_length=self.max_length)

    def score(self, query: str, texts: list[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        scores = self._model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in scores]


class CachedReranker:
    """Scores are kept on disk: two runs over the same pairs compute them once."""

    def __init__(self, reranker: Reranker, path: Path) -> None:
        self._reranker, self._path = reranker, path
        self.name, self.max_length = reranker.name, reranker.max_length
        self._scores: dict[str, float] = json.loads(path.read_text()) if path.exists() else {}

    def _key(self, query: str, text: str) -> str:
        key: list[str | int] = [self.name, query, text]
        if self.max_length != _FIRST_MAX_LENGTH:
            key.append(self.max_length)
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()

    def score(self, query: str, texts: list[str]) -> list[float]:
        keys = [self._key(query, text) for text in texts]
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in self._scores}
        if missing:
            found = self._reranker.score(query, list(missing.values()))
            self._scores.update(zip(missing, found, strict=True))
            self._path.parent.mkdir(parents=True, exist_ok=True)
            partial = self._path.with_suffix(".part")
            partial.write_text(json.dumps(self._scores))
            partial.replace(self._path)
        return [self._scores[k] for k in keys]


def reorder(
    reranker: Reranker,
    query: str,
    texts: list[str],
    order: list[int],
    candidates: int = CANDIDATES,
) -> list[tuple[int, float]]:
    """The first candidates by the reranker, then the rest as they were, with a falling score."""
    head, tail = order[:candidates], order[candidates:]
    scores = reranker.score(query, [texts[i] for i in head])
    ranked = sorted(zip(head, scores, strict=True), key=lambda item: -item[1])
    lowest = min(scores, default=0.0)
    return ranked + [(i, lowest - rank) for rank, i in enumerate(tail, start=1)]
