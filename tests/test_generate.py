import json

import pytest

from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.generate import build_request, predict
from br_tax_rag.llm import Reply, Usage
from br_tax_rag.predictions import Retrieved

QUESTION = Question(
    id="001",
    text="Qual o limite?",
    answer="GABARITO SECRETO",
    gold_docs={"Lei nº 9.250"},
    gold_articles={("Lei nº 9.250", "8")},
    links=(),
)
CHUNKS = [
    Chunk(doc_id=f"Lei nº {n}", text=f"Texto {n}.", articles=["8", "9"] if n else [])
    for n in range(5)
]


def reply(text: str, status: str = "ok") -> Reply:
    usage = Usage(input_tokens=10, output_tokens=7, reasoning_tokens=3)
    return Reply(text=text, status=status, usage=usage, cost_usd=0.5, latency_ms=12)


def test_the_rag_prompt_holds_the_five_excerpts_and_their_labels() -> None:
    request = build_request(QUESTION, CHUNKS)
    assert "Qual o limite?" in request.input
    assert "[1] Lei nº 0 (artigos: nenhum)\nTexto 0." in request.input
    assert "[5] Lei nº 4 (artigos: 8, 9)\nTexto 4." in request.input
    assert "trechos" in request.instructions


def test_the_closed_book_prompt_has_no_excerpt_and_neither_prompt_sees_the_gold() -> None:
    closed = build_request(QUESTION, None)
    assert closed.input == "Pergunta: Qual o limite?"
    assert "trechos" not in closed.instructions
    for request in (closed, build_request(QUESTION, CHUNKS)):
        assert "SECRETO" not in request.input + request.instructions


def test_the_schema_is_strict() -> None:
    schema = build_request(QUESTION, None).schema_
    for part in (schema, *schema["$defs"].values()):
        assert part["additionalProperties"] is False
        assert set(part["required"]) == set(part["properties"])


def test_a_good_reply_becomes_a_prediction_with_its_usage() -> None:
    text = json.dumps(
        {
            "answer": "R$ 1.",
            "citations": [{"law": "Lei nº 1", "article": None}],
            "insufficient": False,
        }
    )
    retrieved = [Retrieved(doc_id="Lei nº 1", score=1.0, in_context=True)]
    row, failure = predict(QUESTION, retrieved, reply(text))
    assert failure is None
    assert (row.question_id, row.answer, row.retrieved) == ("001", "R$ 1.", retrieved)
    assert [(c.doc_id, c.article) for c in row.citations] == [("Lei nº 1", None)]
    assert (row.input_tokens, row.output_tokens, row.reasoning_tokens) == (10, 7, 3)
    assert (row.cost_usd, row.latency_ms) == (0.5, 12)


@pytest.mark.parametrize(
    ("text", "status", "failure"),
    [
        ("not json", "ok", "malformed"),
        ('{"answer": "x"}', "ok", "malformed"),
        ('{"answer": "Resp', "incomplete", "incomplete"),
        ("", "refusal", "refusal"),
    ],
)
def test_a_bad_reply_is_an_empty_answer_that_still_costs(
    text: str, status: str, failure: str
) -> None:
    row, found = predict(QUESTION, [], reply(text, status))
    assert (found, row.answer, row.citations) == (failure, "", [])
    assert row.cost_usd == 0.5


def test_both_variants_say_which_tax_year_the_questions_are_about() -> None:
    for context in (None, []):
        instructions = build_request(QUESTION, context).instructions
        assert "exercício de 2024, ano-calendário de 2023" in instructions


def test_both_variants_ask_the_same_things_except_where_the_answer_comes_from() -> None:
    closed = build_request(QUESTION, None).instructions
    rag = build_request(QUESTION, []).instructions

    own = closed.removesuffix(" Use o seu próprio conhecimento.")
    assert own == rag.removesuffix(" Use os trechos de legislação fornecidos.")
    assert "número e o ano" in own
    assert "insufficient" in own
    assert "insufficient" in build_request(QUESTION, None).schema_["required"]
