import pytest

from br_tax_rag.errors import Signals, classify

OK = Signals()


@pytest.mark.parametrize(
    ("signals", "category"),
    [
        (Signals(doc_retrieved=False), "retrieval.doc_missed"),
        (Signals(doc_in_context=False), "retrieval.cut_off"),
        (Signals(article_in_context=False), "retrieval.article_missed"),
        (Signals(empty=True), "generation.empty"),
        (Signals(values_ok=False), "generation.missing_value"),
        (Signals(values_ok=False, extra_value=True), "generation.wrong_value"),
        (Signals(all_docs_retrieved=False), "retrieval.doc_partial"),
        (Signals(all_gold_cited=False), "citation.partial"),
        (Signals(outside_corpus=True), "citation.outside_corpus"),
        (Signals(invented=True), "citation.invented"),
        (Signals(gold_cited=False), "citation.wrong"),
    ],
)
def test_each_category(signals: Signals, category: str) -> None:
    assert classify(signals) == [category]


def test_no_problem_no_category() -> None:
    assert classify(OK) == []


def test_first_failing_stage_is_primary() -> None:
    signals = Signals(doc_retrieved=False, doc_in_context=False, values_ok=False, gold_cited=False)
    assert classify(signals) == [
        "retrieval.doc_missed",
        "generation.missing_value",
        "citation.wrong",
    ]


def test_empty_answer_has_no_value_or_citation_errors() -> None:
    assert classify(Signals(empty=True, values_ok=False, gold_cited=False)) == ["generation.empty"]
