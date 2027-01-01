from br_tax_rag.bm25 import Bm25, fuse, words
from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.embed import FakeEmbedder
from br_tax_rag.index import Index
from br_tax_rag.retrieve import retrieve


def test_words_ignore_case_and_accents_and_keep_numbers() -> None:
    assert words("Dedução da Lei nº 9.250!") == ["deducao", "da", "lei", "no", "9", "250"]


def test_the_rarer_word_weighs_more_and_texts_without_it_are_left_out() -> None:
    ranking = Bm25(["imposto sobre renda", "imposto laudêmio", "imposto", "nada"]).rank(
        "o imposto do laudemio"
    )

    assert ranking[0] == 1
    assert 3 not in ranking and sorted(ranking) == [0, 1, 2]


def test_fusion_puts_first_what_both_rankings_like() -> None:
    order, scores = zip(*fuse([[0, 1, 2], [2, 1]]), strict=True)

    assert order == (2, 1, 0)
    assert scores[0] == 1 / 63 + 1 / 61


def test_hybrid_search_brings_up_the_passage_with_the_exact_word() -> None:
    texts = [f"tema comum numero{n}" for n in range(30)] + ["tema comum laudemio"]
    chunks = [Chunk(doc_id=f"Lei nº {n}", text=t, articles=[]) for n, t in enumerate(texts)]
    index = Index.build(chunks, FakeEmbedder())
    asked = Question(
        id="001", text="laudemio", answer="", gold_docs=set(), gold_articles=set(), links=()
    )

    [row] = retrieve(index, [asked], FakeEmbedder(), Bm25(texts))

    assert "Lei nº 30" in [r.doc_id for r in row.retrieved if r.in_context]
