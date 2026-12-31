import pytest

from br_tax_rag.metrics.citations import precision_recall_f1
from br_tax_rag.metrics.retrieval import recall_at_k, reciprocal_rank
from br_tax_rag.metrics.values import extract_values


def test_recall_and_reciprocal_rank_ignore_repeats() -> None:
    ranked = ["x", "x", "a", "y", "b"]
    assert recall_at_k(ranked, {"a", "b"}, k=2) == 0.5
    assert recall_at_k(ranked, {"a", "b"}, k=5) == 1.0
    assert reciprocal_rank(ranked, {"a", "b"}) == 0.5
    assert reciprocal_rank(["z"], {"a"}) == 0.0


def test_precision_recall_f1() -> None:
    assert precision_recall_f1({"a", "c"}, {"a", "b"}) == (0.5, 0.5, 0.5)
    assert precision_recall_f1(set(), {"a"}) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("R$ 2.112,00", "R$2.112"),
        ("R$ 1,5 mil", "R$ 1.500,00"),
        ("20%", "20,0 %"),
        ("15/03/2024", "15 de março de 2024"),
        ("1º de maio de 2024", "01.05.2024"),
        ("5 (cinco) anos", "5 anos"),
        ("180 (cento e oitenta) dias", "180 dias"),
    ],
)
def test_same_value_different_spelling(left: str, right: str) -> None:
    assert extract_values(left) == extract_values(right) != set()


def test_law_dates_and_numbers_are_not_values() -> None:
    assert extract_values("Lei nº 9.250, de 26 de dezembro de 1995, art. 25") == set()


def test_different_values_differ() -> None:
    assert extract_values("R$ 100,00") != extract_values("R$ 100,50")
    assert extract_values("2 meses") != extract_values("2 anos")


@pytest.mark.parametrize(
    "mention",
    [
        "Instrução\nNormativa SRF nº 81, de 11 de outubro de 2001",
        "Instrução Normativa SRF\nnº 208, de 27 de setembro de 2002",
        "Ato Declaratório PGFN nº 5, de 16  de novembro de 2006",
        "Resolução CGSN nº 140, de 22 de\nmaio de 2018",
        "Emenda Constitucional nº 45, de 30 de dezembro de\n2004",
    ],
)
def test_law_dates_are_ignored_across_line_breaks(mention: str) -> None:
    assert extract_values(mention) == set()
