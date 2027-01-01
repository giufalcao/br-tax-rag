import pytest

from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.embed import FakeEmbedder
from br_tax_rag.index import Index
from br_tax_rag.retrieve import oracle_context, retrieve, search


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


def _passage(doc: str, text: str, *articles: str) -> Chunk:
    return Chunk(doc_id=doc, text=text, articles=list(articles))


def _asks(*gold: tuple[str, str]) -> Question:
    docs = {doc for doc, _ in gold}
    return Question(id="1", text="?", answer="", gold_docs=docs, gold_articles=set(gold), links=())


TAIL = "Art. 1 Primeiro artigo, curto. Art. 2 Come"
BODY = "ça aqui e o corpo inteiro do segundo artigo fica neste trecho, que é o que importa."
LAW = TAIL + BODY


def test_the_oracle_picks_the_passage_that_holds_most_of_the_article() -> None:
    first, second = _passage("A", TAIL, "1", "2"), _passage("A", BODY, "2")
    searched = [_passage("C", "outro", "5")]
    context = oracle_context(_asks(("A", "2")), [first, second], {"A": LAW}, searched, size=2)
    assert context == [second, searched[0]]


def test_the_oracle_covers_every_cited_article_without_repeating_passages() -> None:
    first, second = _passage("A", TAIL, "1", "2"), _passage("A", BODY, "2")
    question = _asks(("A", "1"), ("A", "2"))
    context = oracle_context(question, [first, second], {"A": LAW}, [first], size=5)
    assert sorted(c.text for c in context) == sorted([TAIL, BODY])


def test_the_oracle_keeps_the_search_when_no_passage_carries_the_cited_articles() -> None:
    searched = [_passage("C", "outro", "5")]
    chunks = [_passage("A", LAW, "1", "2")]
    assert oracle_context(_asks(("X", "1")), chunks, {"A": LAW}, searched) == searched


def test_the_oracle_skips_a_cited_document_that_has_no_articles() -> None:
    searched = [_passage("C", "outro", "5")]
    chunks = [_passage("A", "um parecer sem artigos")]
    documents = {"A": "um parecer sem artigos"}
    assert oracle_context(_asks(("A", "1")), chunks, documents, searched) == searched


def test_a_depth_keeps_more_chunks_than_the_laws_alone_need() -> None:
    [short] = retrieve(index(25, 3), [question("001", "tema0")], FakeEmbedder())
    [deep] = retrieve(index(25, 3), [question("001", "tema0")], FakeEmbedder(), depth=70)
    assert len(short.retrieved) < len(deep.retrieved) == 70
    assert deep.retrieved[: len(short.retrieved)] == short.retrieved


def test_the_token_count_of_a_chunk_goes_into_the_prediction_when_there_is_one() -> None:
    chunk = Chunk(doc_id="Lei nº 1", text="tema", articles=[])
    for tokens, saved in ((7, {"tokens": 7}), (None, {})):
        stored = chunk.model_copy(update={"tokens": tokens})
        [row] = retrieve(
            Index.build([stored], FakeEmbedder()), [question("001", "tema")], FakeEmbedder()
        )
        dumped = row.retrieved[0].model_dump()
        assert {k: dumped[k] for k in dumped if k == "tokens"} == saved


def test_the_oracle_finds_a_chunk_with_a_header_by_its_position() -> None:
    body = "Art. 7 O artigo pedido."
    chunk = Chunk(doc_id="A", text=f"A | art. 7\n{body}", articles=["7"], head=11, start=4)
    searched = [_passage("C", "outro", "5")]
    found = {"A": [(4, "7"), (4 + len(body), None)]}
    context = oracle_context(
        _asks(("A", "7")), [chunk], {"A": f"Xyz {body}"}, searched, size=2, located=found
    )
    assert context == [chunk, searched[0]]


def test_a_token_budget_sets_how_much_the_model_reads() -> None:
    sized = [c.model_copy(update={"tokens": 10}) for c in index(25, 3).chunks]
    stored = Index.build(sized, FakeEmbedder())
    for budget, read in ((70, 7), (75, 7), (30, 3), (None, 5)):
        [(row, context)] = search(
            stored, [question("001", "tema0")], FakeEmbedder(), context_tokens=budget
        )
        assert len(context) == read
        assert [r.in_context for r in row.retrieved[: read + 1]] == [True] * read + [False]


def test_a_token_budget_needs_an_index_with_token_counts() -> None:
    with pytest.raises(ValueError, match="no token counts"):
        search(index(2, 3), [question("001", "tema0")], FakeEmbedder(), context_tokens=70)
