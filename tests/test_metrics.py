import pytest

from br_tax_rag.metrics.citations import precision_recall_f1
from br_tax_rag.metrics.retrieval import recall_at_k, reciprocal_rank
from br_tax_rag.metrics.values import conflicts, extract_values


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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("R$ 5 milhões", ("money", "5000000.00")),
        ("R$ 1,5 milhão", ("money", "1500000.00")),
        ("R$ 1 bilhão", ("money", "1000000000.00")),
        ("27.5%", ("percent", "27.5")),
        ("R$ 2112.50", ("money", "2112.50")),
        ("1.000 dias", ("day", "1000")),
    ],
)
def test_scales_and_decimal_points(text: str, expected: tuple[str, str]) -> None:
    assert extract_values(text) == {expected}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A lei fixa 15% conforme o Decreto nº 9.580", ("percent", "15")),
        (
            "A lei permite deduzir R$ 500 conforme a Instrução Normativa RFB nº 1.500",
            ("money", "500.00"),
        ),
    ],
)
def test_values_between_a_law_word_and_a_number_survive(
    text: str, expected: tuple[str, str]
) -> None:
    assert extract_values(text) == {expected}


def test_precision_and_recall_are_not_interchangeable() -> None:
    precision, recall, f1 = precision_recall_f1({"a", "x", "y", "z"}, {"a", "b"})
    assert (precision, recall) == (0.25, 0.5)
    assert f1 == pytest.approx(1 / 3)


def test_recall_divides_by_the_gold_size_only() -> None:
    assert recall_at_k(["a", "x", "y"], {"a"}, k=3) == 1.0


@pytest.mark.parametrize(
    "mention",
    [
        "Conforme a Lei 9.250, de 26 de dezembro de 1995, sim.",
        "Instrução Normativa RFB 1.500, de 29 de outubro de 2014",
        "Lei nº 9.250, de 26/12/1995",
        "Solução de Consulta SRRF06/Disit nº 6.007, de 25 de março de 2019",
    ],
)
def test_law_dates_are_ignored_with_or_without_the_number_sign(mention: str) -> None:
    assert extract_values(mention) == set()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "A lei fixa o prazo de 5 anos, até 15 de março de 2024",
            {("year", "5"), ("date", "2024-03-15")},
        ),
        ("O decreto vale em 2024, de 1º de janeiro de 2024", {("date", "2024-01-01")}),
    ],
)
def test_dates_set_by_a_law_are_still_values(text: str, expected: set[tuple[str, str]]) -> None:
    assert extract_values(text) == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("10% e R$ 5", True), ("R$ 100, 10% e 20%", False), ("R$ 100", False), ("Sim.", False)],
)
def test_conflict_needs_another_value_of_the_missing_kind(answer: str, expected: bool) -> None:
    assert conflicts(extract_values(answer), extract_values("R$ 100 e 10%, em 2 meses")) is expected


def test_durations_in_other_units_conflict() -> None:
    assert conflicts(extract_values("2 anos"), extract_values("2 meses"))


@pytest.mark.parametrize(
    "mention",
    [
        "IN RFB nº 1.500, de 29 de outubro de 2014",
        "MP nº 2.158-35, de 24 de agosto de 2001",
        "Medida Provisória nº 2.158- 35, de 24 de agosto de 2001",
        "ADI RFB nº 12, de 3 de maio de 2007",
        "Nota PGFN/CRJ nº 1.104, de 9 de outubro de 2017",
        "Circular nº 3.432, de 3 de fevereiro de 2009",
        "Leis nº 9.250, de 26 de dezembro de 1995, e nº 9.532, de 10 de dezembro de 1997",
        "Medidas Provisórias nºs 497, de 27 de julho de 2010, e 670, de 10 de março de 2015",
    ],
)
def test_dates_of_other_kinds_of_law_are_ignored(mention: str) -> None:
    assert extract_values(mention) == set()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "A ADI nº 5.422 transitou em julgado em 5 de novembro de 2022",
            {("date", "2022-11-05")},
        ),
        (
            "A Lei nº 9.250, de 26 de dezembro de 1995, e 30 de abril de 2024",
            {("date", "2024-04-30")},
        ),
    ],
)
def test_dates_that_only_follow_a_law_are_still_values(
    text: str, expected: set[tuple[str, str]]
) -> None:
    assert extract_values(text) == expected
