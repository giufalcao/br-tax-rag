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
        (Signals(values_ok=False, conflicting_value=True), "generation.wrong_value"),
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


@pytest.mark.parametrize(
    ("failure", "primary"),
    [
        ({"doc_in_context": False}, "retrieval.cut_off"),
        ({"article_in_context": False}, "retrieval.article_missed"),
        ({"empty": True}, "generation.empty"),
        ({"values_ok": False}, "generation.missing_value"),
        ({"gold_cited": False}, "citation.wrong"),
    ],
)
def test_partial_retrieval_never_hides_a_failed_stage(
    failure: dict[str, bool], primary: str
) -> None:
    assert classify(Signals(all_docs_retrieved=False, **failure)) == [
        primary,
        "retrieval.doc_partial",
    ]


@pytest.mark.parametrize("problem", ["outside_corpus", "invented"])
@pytest.mark.parametrize("miss", ["gold_cited", "all_gold_cited"])
def test_unusable_citation_is_not_also_wrong_or_partial(problem: str, miss: str) -> None:
    assert classify(Signals(**{problem: True, miss: False})) == [f"citation.{problem}"]
