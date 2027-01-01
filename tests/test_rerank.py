import hashlib
import json
from pathlib import Path

from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.embed import FakeEmbedder
from br_tax_rag.index import Index
from br_tax_rag.rerank import CachedReranker, FakeReranker, reorder
from br_tax_rag.retrieve import retrieve


class Counting(FakeReranker):
    def __init__(self) -> None:
        self.seen: list[str] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.seen += texts
        return super().score(query, texts)


def test_only_the_first_candidates_move() -> None:
    texts = ["nada", "laudemio pago", "nada", "laudemio"]

    order = reorder(FakeReranker(), "laudemio pago", texts, [0, 1, 2, 3], candidates=2)

    assert [position for position, _ in order] == [1, 0, 2, 3]


def test_a_pair_is_scored_once_even_in_another_run(tmp_path: Path) -> None:
    path, model = tmp_path / "scores.json", Counting()
    first = CachedReranker(model, path).score("q", ["a", "b"])

    assert CachedReranker(model, path).score("q", ["b", "a"]) == first[::-1]
    assert model.seen == ["a", "b"]


def test_search_reads_the_reranked_order() -> None:
    texts = [f"tema numero{n}" for n in range(20)] + ["tema laudemio pago"]
    chunks = [Chunk(doc_id=f"Lei nº {n}", text=t, articles=[]) for n, t in enumerate(texts)]
    index = Index.build(chunks, FakeEmbedder())
    asked = Question(
        id="001",
        text="tema laudemio pago",
        answer="",
        gold_docs=set(),
        gold_articles=set(),
        links=(),
    )

    [row] = retrieve(index, [asked], FakeEmbedder(), reranker=FakeReranker())

    assert row.retrieved[0].doc_id == "Lei nº 20"
    assert row.retrieved[0].in_context


def test_the_number_of_candidates_can_be_raised() -> None:
    texts = [f"tema numero{n}" for n in range(25)] + ["tema laudemio pago"]
    chunks = [Chunk(doc_id=f"Lei nº {n}", text=t, articles=[]) for n, t in enumerate(texts)]
    model = Counting()
    asked = Question(
        id="001", text="tema", answer="", gold_docs=set(), gold_articles=set(), links=()
    )

    retrieve(Index.build(chunks, FakeEmbedder()), [asked], FakeEmbedder(), reranker=model)
    assert len(model.seen) == 20
    model.seen = []
    retrieve(
        Index.build(chunks, FakeEmbedder()),
        [asked],
        FakeEmbedder(),
        reranker=model,
        candidates=26,
    )
    assert len(model.seen) == 26


def test_the_cache_keeps_old_scores_and_tells_settings_apart(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    # The key of the scores already on disk: computed with 1024 tokens.
    old = hashlib.sha256(json.dumps(["fake", "q", "a"]).encode()).hexdigest()
    path.write_text(json.dumps({old: 7.0}))
    model = Counting()

    assert CachedReranker(model, path).score("q", ["a"]) == [7.0]
    model.max_length = 512
    assert CachedReranker(model, path).score("q", ["a"]) != [7.0]
    model.max_length, model.name = 1024, "fake@another-revision"
    assert CachedReranker(model, path).score("q", ["a"]) != [7.0]
    assert model.seen == ["a", "a"]
