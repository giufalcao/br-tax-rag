from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.embed import FakeEmbedder
from br_tax_rag.index import Index
from br_tax_rag.retrieve import oracle_context, retrieve


def question(number: str, text: str) -> Question:
    return Question(id=number, text=text, answer="", gold_docs=set(), gold_articles=set(), links=())


def index(laws: int, chunks_per_law: int) -> Index:
    chunks = [
        Chunk(doc_id=f"Lei nº {law:02}", text=f"tema{law}", articles=[str(n)])
        for law in range(laws)
        for n in range(chunks_per_law)
    ]
    return Index.build(chunks, FakeEmbedder())


def test_goes_down_the_ranking_until_twenty_distinct_laws() -> None:
    [prediction] = retrieve(index(25, 3), [question("001", "tema0")], FakeEmbedder())
    laws = list(dict.fromkeys(r.doc_id for r in prediction.retrieved))
    assert len(laws) == 20
    # The list ends at the first chunk of the twentieth law.
    assert [r.doc_id for r in prediction.retrieved].count(laws[-1]) == 1
    assert prediction.retrieved[-1].doc_id == laws[-1]


def test_the_first_five_chunks_are_the_context_and_nothing_is_answered() -> None:
    [prediction] = retrieve(index(25, 3), [question("001", "tema0")], FakeEmbedder())
    assert [r.in_context for r in prediction.retrieved][:7] == [True] * 5 + [False] * 2
    assert sum(r.in_context for r in prediction.retrieved) == 5
    assert (prediction.question_id, prediction.answer, prediction.citations) == ("001", "", [])
    assert prediction.retrieved[0].doc_id == "Lei nº 00"
    assert prediction.retrieved[0].articles == ["0"]


def test_fewer_laws_than_wanted_gives_the_whole_ranking() -> None:
    [prediction] = retrieve(index(3, 4), [question("001", "tema1")], FakeEmbedder())
    assert len(prediction.retrieved) == 12


def _passage(doc: str, *articles: str) -> Chunk:
    return Chunk(doc_id=doc, text=f"{doc} {articles}", articles=list(articles))


def _asks(*gold: tuple[str, str]) -> Question:
    return Question(
        id="1",
        text="?",
        answer="",
        gold_docs={d for d, _ in gold},
        gold_articles=set(gold),
        links=(),
    )


def test_the_oracle_reads_the_cited_articles_first_and_completes_with_the_search() -> None:
    chunks = [_passage("A", "1"), _passage("A", "2", "3"), _passage("B", "9")]
    searched = [_passage("C", "5"), chunks[0]]
    question = _asks(("A", "1"), ("A", "2"), ("A", "3"))
    context = oracle_context(question, chunks, searched, size=3)
    assert context == [chunks[1], chunks[0], searched[0]]  # most articles first, no repeats


def test_the_oracle_keeps_the_search_when_no_passage_carries_the_cited_articles() -> None:
    searched = [_passage("C", "5")]
    assert oracle_context(_asks(("X", "1")), [_passage("A", "1")], searched) == searched
