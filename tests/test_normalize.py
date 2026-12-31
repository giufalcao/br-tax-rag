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
