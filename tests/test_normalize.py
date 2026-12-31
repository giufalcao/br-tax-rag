import pytest

from br_tax_rag.normalize import LawResolver, article_ids


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8º", ["8"]),
        ("8", ["8"]),
        ("art. 132", ["132"]),
        ("1.003", ["1003"]),
        ("83-A", ["83-A"]),
        ("10 a 13", ["10", "11", "12", "13"]),
        ("1º a 3", ["1", "2", "3"]),
        ("53 a 54 e 65", ["53", "54", "65"]),
        ("35, inciso VII, “c”", ["35"]),
        ("Capítulo III", []),
        ("XII", []),
        ("item 4", []),
        ("", []),
    ],
)
def test_article_ids(raw: str, expected: list[str]) -> None:
    assert article_ids(raw) == expected


RESOLVER = LawResolver(
    [
        "Lei nº 9.250, de 26 de dezembro de 1995",
        "Lei Complementar nº 123",
        "Instrução Normativa RFB nº 2.178, de 5 de março de 2024",
        "Decreto nº 9.580",
        "Código Civil",
    ]
)


@pytest.mark.parametrize(
    ("mention", "expected"),
    [
        ("Lei 9250/95", "Lei nº 9.250, de 26 de dezembro de 1995"),
        ("lei n. 9.250, de 1995", "Lei nº 9.250, de 26 de dezembro de 1995"),
        ("Lei Complementar 123/2006", "Lei Complementar nº 123"),
        ("IN RFB nº 2178", "Instrução Normativa RFB nº 2.178, de 5 de março de 2024"),
        ("Decreto nº 9.580, de 22 de novembro de 2018", "Decreto nº 9.580"),
        ("codigo civil", "Código Civil"),
        ("Lei nº 1", None),
    ],
)
def test_resolves_law_mentions(mention: str, expected: str | None) -> None:
    assert RESOLVER.resolve(mention) == expected


def test_ambiguous_key_resolves_only_by_exact_name() -> None:
    resolver = LawResolver(["Ato nº 5, de 1991", "Ato nº 5, de 1995"])
    assert resolver.resolve("Ato nº 5") is None
    assert resolver.resolve("Ato nº 5, de 1995") == "Ato nº 5, de 1995"


def test_year_picks_between_laws_that_share_a_number() -> None:
    resolver = LawResolver(["Parecer Normativo nº 1, de 1985", "Parecer Normativo nº 1, de 1994"])
    assert resolver.resolve("Parecer Normativo 1/1994") == "Parecer Normativo nº 1, de 1994"
    assert resolver.resolve("Parecer Normativo nº 1, de 3 de maio de 1985") == (
        "Parecer Normativo nº 1, de 1985"
    )


def test_number_after_the_marker_wins_over_earlier_years() -> None:
    resolver = LawResolver(["Decreto nº 9.580, de 22 de novembro de 2018"])
    mention = "Decreto RIR/2018, Decreto nº 9.580"
    assert resolver.resolve(mention) == "Decreto nº 9.580, de 22 de novembro de 2018"


def test_punctuation_in_the_issuer_does_not_matter() -> None:
    resolver = LawResolver(["Parecer PGFNCAT nº 815 2010"])
    assert resolver.resolve("Parecer PGFN/CAT nº 815/2010") == "Parecer PGFNCAT nº 815 2010"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8.º", ["8"]),
        ("8-a", ["8-A"]),
        ("arts. 8º ao 10", ["8", "9", "10"]),
        ("8, 9 e 10", ["8", "9", "10"]),
        ("35, § 2º", ["35"]),
    ],
)
def test_more_article_spellings(raw: str, expected: list[str]) -> None:
    assert article_ids(raw) == expected


DECREE = "Decreto nº 9.580, de 22 de novembro de 2018"
RIR = "Regulamento do Imposto sobre a Renda - RIR/2018, aprovado pelo " + DECREE
TITLES = {
    RIR: DECREE,
    "Constituição Federal": "Constituição Federal de 1988",
    "Decreto-Lei nº 5.452, de 1º de maio de 1943 (CLT)": "Lei nº 5.452",
    "Lei nº 9.430, de 27 de dezembro de 1996": "Lei nº 9.430",
}
TITLED = LawResolver(
    [
        DECREE,
        "Constituição Federal de 1988",
        "Lei nº 5.452",
        "Lei nº 9.430",
        "Lei nº 9.250, de 26 de dezembro de 1995",
        "Parecer PGFN nº 701 2016",
        "Medida Provisória nº 2.158",
        "Lei nº 58",
    ],
    titles=TITLES,
)


@pytest.mark.parametrize(
    ("mention", "expected"),
    [
        (RIR, DECREE),
        (RIR.replace(" - ", " – "), DECREE),
        ("RIR/2018", DECREE),
        ("Regulamento do Imposto sobre a Renda (RIR/2018)", DECREE),
        ("Constituição Federal", "Constituição Federal de 1988"),
        ("Lei n.º 9.250", "Lei nº 9.250, de 26 de dezembro de 1995"),
        ("Lei Nº9250", "Lei nº 9.250, de 26 de dezembro de 1995"),
        ("Decreto-Lei nº 5.452", "Lei nº 5.452"),
        ("Parecer PGFN/CRJ/Nº 701/2016", "Parecer PGFN nº 701 2016"),
        ("MP nº 2.158-35, de 2001", "Medida Provisória nº 2.158"),
        ("Lei nº 58", "Lei nº 58"),
    ],
)
def test_resolves_the_dataset_spellings(mention: str, expected: str) -> None:
    assert TITLED.resolve(mention) == expected


@pytest.mark.parametrize(
    "mention",
    [
        "Lei nº 9.250, de 1950",
        "Lei 9250/50",
        "Lei nº 9.430, de 1950",
        "Decreto nº 9.580, de 1º de maio de 1950",
    ],
)
def test_contradicting_year_resolves_to_nothing(mention: str) -> None:
    assert TITLED.resolve(mention) is None


def test_approving_clause_is_not_part_of_the_kind() -> None:
    resolver = LawResolver([DECREE])
    assert resolver.resolve(RIR) == DECREE


def test_year_learned_from_one_name_holds_for_the_others() -> None:
    title = "Ato Declaratório Interpretativo SRF nº 26, de 2003"
    resolver = LawResolver(
        ["Ato Declaratório SRF nº 26"], titles={title: "Ato Declaratório SRF nº 26"}
    )
    assert resolver.resolve("Ato Declaratório SRF nº 26, de 1950") is None
    assert resolver.resolve("Ato Declaratório SRF nº 26, de 2003") == "Ato Declaratório SRF nº 26"


CIRCULAR = "Circular do Banco Central do Brasil nº 3.432, de 3 de fevereiro de 2009"
MISLABELLED = "Regulamento da Receita Federal do Brasil - RIR/2018"  # as in the dataset


@pytest.mark.parametrize("mention", ["Decreto nº 9.580", "Decreto 9.580", "RIR/2018", DECREE])
def test_title_of_another_document_does_not_take_a_corpus_number(mention: str) -> None:
    resolver = LawResolver([DECREE, CIRCULAR], titles={MISLABELLED: CIRCULAR, RIR: DECREE})
    assert resolver.resolve(mention) == DECREE
    assert resolver.resolve(MISLABELLED) == CIRCULAR


@pytest.mark.parametrize(
    "mention",
    [
        "Lei nº 9.250, de 26/12/95",
        "Lei nº 9.250, de 26-12-1995",
        "Lei nº 9.250/1995, atualizada em 01/01/2024",
        "Lei nº 9.250 (tabela de 2024)",
        "Lei nº 9.250, com redação dada pela Lei nº 11.052, de 2004",
        "Lei nº 9.250, de 26 de dezembro",
    ],
)
def test_only_the_date_right_after_the_number_is_the_year(mention: str) -> None:
    assert TITLED.resolve(mention) == "Lei nº 9.250, de 26 de dezembro de 1995"


@pytest.mark.parametrize("mention", ["Lei nº 9.250, de 26/12/50", "Lei nº 9.250, de 26-12-1950"])
def test_contradicting_numeric_date_resolves_to_nothing(mention: str) -> None:
    assert TITLED.resolve(mention) is None


def test_law_in_parentheses_after_its_common_name_resolves() -> None:
    assert TITLED.resolve("Regulamento do Imposto de Renda (Decreto nº 9.580/2018)") == DECREE


@pytest.mark.parametrize(
    "mention", ["RIR/99", "RIR/1999", "Regulamento do Imposto de Renda de 1999"]
)
def test_previous_income_tax_regulation_is_decree_3000(mention: str) -> None:
    assert LawResolver([DECREE, "Decreto nº 3.000"]).resolve(mention) == "Decreto nº 3.000"


def test_a_false_year_is_rejected_with_month_and_no_day() -> None:
    resolver = LawResolver(["Lei nº 9.250, de 1995"])
    assert resolver.resolve("Lei nº 9.250, de dezembro de 1950") is None
    assert resolver.resolve("Lei nº 9.250, de dezembro de 1995") == "Lei nº 9.250, de 1995"
