import math

import pytest

from br_tax_rag.metrics.citations import precision_recall_f1
from br_tax_rag.metrics.overlap import bleu, rouge_l
from br_tax_rag.metrics.retrieval import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    recall_within_budget,
    reciprocal_rank,
)
from br_tax_rag.metrics.values import conflicts, extract_values

# One list per retrieved chunk, in rank order. The second chunk names nothing.
CHUNKS = [["x"], [], ["a", "y"], ["x"], ["b"]]


@pytest.mark.parametrize(
    ("k", "recall", "hit", "precision", "ndcg"),
    [
        (2, 0.0, 0.0, 0.0, 0.0),
        # items: x, (nothing), a, y -> a is third: 0.5 / (1 + 1/log2(3))
        (4, 0.5, 1.0, 0.25, 0.306574),
        # b is fifth: (0.5 + 1/log2(6)) / (1 + 1/log2(3))
        (5, 1.0, 1.0, 0.4, 0.543771),
    ],
)
def test_the_cut_is_the_first_k_chunks(
    k: int, recall: float, hit: float, precision: float, ndcg: float
) -> None:
    gold = {"a", "b"}
    assert recall_at_k(CHUNKS, gold, k) == recall
    assert hit_at_k(CHUNKS, gold, k) == hit
    assert precision_at_k(CHUNKS, gold, k) == precision
    assert ndcg_at_k(CHUNKS, gold, k) == pytest.approx(ndcg, abs=1e-6)


def test_reciprocal_rank_counts_chunks() -> None:
    assert reciprocal_rank(CHUNKS, {"a", "b"}) == pytest.approx(1 / 3)
    assert reciprocal_rank([["a"], ["a"]], {"a"}) == 1.0
    assert reciprocal_rank([["z"], []], {"a"}) == 0.0


@pytest.mark.parametrize(
    ("chunks", "gold"),
    [
        ([["7", "8"]], {"8"}),
        ([[str(n) for n in range(1, 41)]], {"40"}),
        ([["g", "other"]], {"g"}),
        ([["other", "other 2", "g"]], {"g"}),
        ([["a", "x", "b"], ["y", "c"]], {"a", "b", "c"}),
        ([["x"], ["y", "a"], [], ["b", "z"]], {"a", "b", "c"}),
    ],
)
def test_order_inside_a_chunk_changes_nothing(chunks: list[list[str]], gold: set[str]) -> None:
    backwards = [chunk[::-1] for chunk in chunks]
    for k in (1, 5):
        assert ndcg_at_k(chunks, gold, k) == ndcg_at_k(backwards, gold, k)


def test_a_gold_item_gains_at_the_position_of_its_first_chunk() -> None:
    assert ndcg_at_k([["x", "y", "a"]], {"a"}, 5) == 1.0
    assert ndcg_at_k([["x"], ["y", "a"], ["a"]], {"a"}, 5) == pytest.approx(1 / math.log2(3))
    # two gold items in the second chunk take positions 2 and 3
    both = ndcg_at_k([["x"], ["a", "b"]], {"a", "b"}, 5)
    assert both == pytest.approx((1 / math.log2(3) + 1 / 2) / (1 + 1 / math.log2(3)))
    # a repeated chunk holds its position, as for the reciprocal rank
    assert ndcg_at_k([["x"], ["x"], ["a"]], {"a"}, 5) == pytest.approx(0.5)


def test_the_ideal_of_ndcg_holds_every_gold_item() -> None:
    assert ndcg_at_k([["a"]], {"a", "b"}, 1) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    # one wide chunk with 6 of 10 gold items does not reach 1
    gold = {str(n) for n in range(10)}
    assert ndcg_at_k([[str(n) for n in range(6)]], gold, 5) < 1.0
    assert ndcg_at_k([sorted(gold)], gold, 5) == 1.0


def test_ndcg_of_a_chunk_with_several_gold_items_needs_no_cap() -> None:
    gold = {"a", "b", "c"}
    assert ndcg_at_k([["a", "b", "c"]], gold, 5) == 1.0
    # a wrong chunk in front of it is a worse ranking, not a tie
    assert ndcg_at_k([["x"], ["a", "b", "c"]], gold, 5) < 1.0
    # nor does a partial answer reach 1
    assert ndcg_at_k([["a", "b", "c"]], gold | {"d"}, 5) < 1.0


def test_one_chunk_with_every_gold_item_scores_one() -> None:
    chunks = [["a", "b", "c"]]
    for metric in (recall_at_k, hit_at_k, precision_at_k, ndcg_at_k):
        assert metric(chunks, {"a", "b", "c"}, 1) == 1.0


def test_precision_divides_by_the_chunks_there_are() -> None:
    assert precision_at_k([["a"]], {"a"}, k=5) == 1.0


def test_nothing_retrieved_scores_zero() -> None:
    for metric in (recall_at_k, hit_at_k, precision_at_k, ndcg_at_k):
        assert metric([], {"a"}, 5) == 0.0


@pytest.mark.parametrize(
    ("answer", "reference", "expected"),
    [
        ("O limite é alto.", "o limite é alto", 1.0),
        ("o limite é baixo", "o limite é alto", 0.75),  # LCS 3 of 4 and 4
        ("é o limite", "o limite é", 2 / 3),  # order matters: LCS 2
        ("isenc\u0327a\u0303o", "isen\u00e7\u00e3o", 1.0),  # same word, two encodings
        ("isencao", "isenção", 0.0),
        ("", "o limite", 0.0),
    ],
)
def test_rouge_l(answer: str, reference: str, expected: float) -> None:
    assert rouge_l(answer, reference) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("answer", "reference", "expected"),
    [
        ("Sim.", "sim", 1.0),
        ("o limite é baixo", "o limite é alto", 0.1875**0.25),  # 3/4 * 3/4 * 2/3 * 1/2
        ("o limite", "o limite é alto", 0.367879),  # brevity penalty exp(1 - 4/2)
        ("a a a a", "a b", (1 / 4 * 1 / 4 * 1 / 3 * 1 / 2) ** 0.25),  # clipped counts
        ("nada", "o limite", 0.0),
        ("", "o limite", 0.0),
    ],
)
def test_bleu(answer: str, reference: str, expected: float) -> None:
    assert bleu(answer, reference) == pytest.approx(expected, abs=1e-6)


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


def test_acronyms_of_norms_count_only_in_capitals() -> None:
    text = "O check-in da parcela 5, de 10/03/2024, foi feito"
    assert extract_values(text) == {("date", "2024-03-10")}


def test_precision_and_recall_are_not_interchangeable() -> None:
    precision, recall, f1 = precision_recall_f1({"a", "x", "y", "z"}, {"a", "b"})
    assert (precision, recall) == (0.25, 0.5)
    assert f1 == pytest.approx(1 / 3)


def test_recall_divides_by_the_gold_size_only() -> None:
    assert recall_at_k([["a"], ["x"], ["y"]], {"a"}, k=3) == 1.0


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


@pytest.mark.parametrize(
    "mention",
    [
        "LC nº 123, de 14 de dezembro de 2006",
        "Súmula Carf nº 43, de 8 de dezembro de 2009",
        "INs RFB nº 1.500, de 29 de outubro de 2014, e nº 1.600, de 15 de dezembro de 2015",
        "Ajustes SINIEF nº 7, de 30/09/2005, nº 9, de 25/10/2007, e 12, de 03/04/2009",
        "Orientações nº 1.500 e 1.600, de 15 de dezembro de 2015",
        "Comunicado n° 5/2010, de 3 de maio de 2010",
    ],
)
def test_the_date_after_a_norm_number_is_part_of_its_name(mention: str) -> None:
    assert extract_values(mention) == set()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("O recibo nº 5 vence em 10/03/2024", {("date", "2024-03-10")}),
        ("A LC nº 123, de 14/12/2006, e 30 de abril de 2024", {("date", "2024-04-30")}),
        ("LC nº 123, de 14/12/2006, fixa 15% e R$ 5", {("percent", "15"), ("money", "5.00")}),
    ],
)
def test_values_around_a_dated_norm_survive(text: str, expected: set[tuple[str, str]]) -> None:
    assert extract_values(text) == expected


@pytest.mark.parametrize(
    "mention",
    [
        "recibo nº 5, de 10/03/2024",
        "processo nº 10.480, de 5 de maio de 2024",
        "parcela nº 3, de 31/05/2024",
        "Nota fiscal nº 123, de 10 de março de 2024",
        "contrato n. 7, de 10/03/2024",
    ],
)
def test_the_date_of_a_numbered_thing_that_is_not_a_norm_is_a_value(mention: str) -> None:
    assert {kind for kind, _ in extract_values(mention)} == {"date"}


@pytest.mark.parametrize(
    "mention",
    [
        "recibo de pagamento nº 5, de 10/03/2024",
        "contrato de locação nº 7, de 10/03/2024",
        "processo administrativo nº 10.480, de 5 de maio de 2024",
        "nota fiscal eletrônica nº 5, de 10/03/2024",
        "recibos nºs 5 e 6, de 10/03/2024",
        "A lei exige o recibo nº 5, de 10/03/2024",
        "cheque nº 1, de 10/03/2024",
        "boleto nº 2, de 10/03/2024",
        "fatura nº 3, de 10/03/2024",
        "protocolo nº 4, de 10/03/2024",
        "guia nº 5, de 10/03/2024",
    ],
)
def test_a_non_norm_keeps_its_date_with_words_before_the_number(mention: str) -> None:
    assert {kind for kind, _ in extract_values(mention)} == {"date"}


def test_a_norm_named_after_a_non_norm_still_hides_its_date() -> None:
    assert extract_values("o contrato da Lei nº 9.250, de 26 de dezembro de 1995") == set()


def test_each_new_gold_item_of_a_chunk_takes_a_position() -> None:
    later = ndcg_at_k([["a", "b"], ["c"]], {"a", "b", "c"}, 5)
    assert later == 1.0
    assert ndcg_at_k([["a", "b"], ["x"], ["c"]], {"a", "b", "c"}, 5) == pytest.approx(
        (1 + 1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3) + 1 / 2)
    )


def test_recall_within_a_budget_stops_at_the_first_chunk_that_does_not_fit() -> None:
    chunks, gold = [{"a"}, {"b"}, {"c"}], {"a", "b", "c"}
    assert recall_within_budget(chunks, [10, 10, 10], gold, 30) == 1.0
    assert recall_within_budget(chunks, [10, 10, 10], gold, 29) == pytest.approx(2 / 3)
    # The third would fit, but it comes after one that does not.
    assert recall_within_budget(chunks, [10, 50, 1], gold, 20) == pytest.approx(1 / 3)
    assert recall_within_budget(chunks, [40, 1, 1], gold, 20) == 0.0
