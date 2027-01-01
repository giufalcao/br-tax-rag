from pathlib import Path

import numpy as np
import pytest

from br_tax_rag.chunking import Chunk
from br_tax_rag.embed import FakeEmbedder
from br_tax_rag.index import Index, InvalidIndex


def chunks(*texts: str) -> list[Chunk]:
    return [Chunk(doc_id=f"Lei nº {n}", text=t, articles=["1"]) for n, t in enumerate(texts)]


def test_the_fake_embedder_is_deterministic_and_normalised() -> None:
    a, b = (FakeEmbedder().encode(["imposto de renda", ""]) for _ in range(2))
    assert np.array_equal(a, b)
    assert a.dtype == np.float32
    assert np.linalg.norm(a, axis=1).tolist() == pytest.approx([1.0, 0.0])


def test_search_ranks_by_similarity_after_saving_and_loading(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    built = chunks("ganho de capital", "pensão alimentícia", "imposto de renda")
    Index.build(built, embedder).save(tmp_path / "index")
    loaded = Index.load(tmp_path / "index")
    ranked = loaded.search(embedder.encode(["pensão alimentícia"])[0])
    assert loaded.embedder == "fake"
    assert loaded.chunks == built
    assert ranked[0][0] == built[1]
    assert [score for _, score in ranked] == sorted((s for _, s in ranked), reverse=True)


def test_ties_keep_the_order_of_the_chunks() -> None:
    index = Index.build(chunks("a b", "a b", "a b"), FakeEmbedder())
    ranked = index.search(FakeEmbedder().encode(["a b"])[0])
    assert [c.doc_id for c, _ in ranked] == ["Lei nº 0", "Lei nº 1", "Lei nº 2"]


def test_nothing_to_index_is_an_error() -> None:
    with pytest.raises(InvalidIndex, match="no chunks"):
        Index.build([], FakeEmbedder())


def test_a_missing_index_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(InvalidIndex, match="run `br-tax-rag index`"):
        Index.load(tmp_path / "nothing")


def test_an_empty_or_inconsistent_index_is_an_error(tmp_path: Path) -> None:
    Index.build(chunks("a", "b"), FakeEmbedder()).save(tmp_path)
    np.save(tmp_path / "vectors.npy", np.zeros((1, 64), dtype=np.float32))
    with pytest.raises(InvalidIndex, match="1 vectors for 2 chunks"):
        Index.load(tmp_path)


def test_the_fake_embedder_counts_words() -> None:
    assert FakeEmbedder().count(["imposto de renda", ""]) == [3, 0]
