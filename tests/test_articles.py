import pytest

from br_tax_rag.articles import find_headings, label


def numbers(text: str) -> list[str]:
    return [number for _, number in find_headings(text) if number]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Art. 1º A partir de 1996. Art. 2o Os valores. Art 3º O presente.", ["1", "2", "3"]),
        ("Seção II Das Deduções Art. 8º A base de cálculo.", ["8"]),
        ("ART. 10. Fica criado. Artigo 11 Fica extinto.", ["10", "11"]),
        ("em sua declaração. Art . 4º O disposto.", ["4"]),
        ("Art. 1.124-A. Separação. Art. 48-A. (VETADO).", ["1124-A", "48-A"]),
    ],
)
def test_headings(text: str, expected: list[str]) -> None:
    assert numbers(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "o disposto no art. 8º desta Lei",
        "nos termos dos arts. 24 e 24-A da Lei nº 9.430",
        "conforme o Art. 8º da norma",
        "(Art. 5º da Lei nº 9.250, de 1995)",
        "Art. 12, do Decreto-Lei nº 1.598",
        'passa a vigorar: "Art. 64. O texto da outra lei."',
        "passa a vigorar: “Art. 64. O texto da outra lei.”",
        "Dispositivos Legais. Art. 97, incisos II e IV, do CTN.",  # a heading has no comma
        '(NR) " Art. 12-A. O texto da outra lei.',  # a space after the opening quote
        "GANHO DE CAPITAL. ISENÇÃO. ART. 39 DA LEI N. 11.196, DE 2005.",
    ],
)
def test_a_mention_or_a_quotation_is_not_a_heading(text: str) -> None:
    assert numbers(text) == []


def test_a_chunk_carries_every_article_whose_text_falls_in_it() -> None:
    headings = [(10, "1"), (100, "2"), (300, "3")]
    assert label(headings, 0, 50) == ["1"]  # the preamble has no article
    assert label(headings, 50, 150) == ["1", "2"]  # 1 carries over
    assert label(headings, 100, 200) == ["2"]  # starts on the heading: nothing carries over
    assert label(headings, 150, 250) == ["2"]
    assert label(headings, 0, 5) == []


def test_a_repeated_article_is_listed_once() -> None:
    assert label([(0, "5"), (40, "5")], 0, 90) == ["5"]


def test_a_quote_that_closes_the_text_before_does_not_hide_the_heading() -> None:
    assert numbers('dos demais idosos." Art. 5º Esta Lei entra em vigor.') == ["5"]


def test_the_text_of_another_norm_quoted_as_a_block_keeps_the_enclosing_article() -> None:
    text = (
        'Art 1º - A CLT passa a vigorar com a seguinte redação: "CAPÍTULO IV Art. 129. Férias. '
        'Art. 130. Período. Art. 153. Multa." Art 2º O Poder Executivo. Art 3º Vigência.'
    )
    assert numbers(text) == ["1", "2", "3"]
    headings = find_headings(text)
    assert label(headings, text.index("Período"), text.index("Multa")) == ["1"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A code with high numbers of its own, quoting a term on the way.
        ('Art. 142. Chama-se: "lançamento". Art. 149. O lançamento.', ["142", "149"]),
        # A law inside a decree restarts at 1 with no quote: both are the document's.
        (
            "Art. 5º Vigência. ANEXO Art. 1º Renda. Art. 2º Lucro. Art. 6º Fim.",
            ["5", "1", "2", "6"],
        ),
        # An inserted article is not a jump.
        ('Art. 12. Diz: "x". Art. 12-A. Outro. Art. 13. Fim.', ["12", "12-A", "13"]),
    ],
)
def test_own_articles_survive_the_quote_rule(text: str, expected: list[str]) -> None:
    assert numbers(text) == expected


@pytest.mark.parametrize("annex", ["ANEXO ÚNICO Súmula", "Anexo I Modelo", "ANEXO Quadro"])
def test_an_annex_without_articles_of_its_own_has_no_label(annex: str) -> None:
    text = f"Art. 1º Aprova. Art. 2º Vigência. FULANO DE TAL {annex} um. Dois."
    headings = find_headings(text)
    assert label(headings, text.index("um."), len(text)) == []
    assert label(headings, 0, len(text)) == ["1", "2"]


def test_a_regulation_approved_as_an_annex_keeps_its_articles() -> None:
    text = "Art. 1º Aprova. Art. 2º Vigência. ANEXO REGULAMENTO Art. 1º Renda. Art. 2º Lucro."
    assert numbers(text) == ["1", "2", "1", "2"]
    assert label(find_headings(text), text.index("REGULAMENTO"), text.index("Renda")) == ["1"]


@pytest.mark.parametrize(
    "mention",
    [
        "o modelo do Anexo I desta Instrução.",
        "O Anexo II da IN passa a valer.",
        "(Anexo II)",
        "Tabela Anexo I, a esta Lei.",
    ],
)
def test_a_mention_of_an_annex_does_not_end_the_articles(mention: str) -> None:
    text = f"Art. 4º Segue {mention} § 1º Mais texto."
    assert label(find_headings(text), text.index("Mais"), len(text)) == ["4"]


def test_a_sequence_that_goes_on_shows_the_annex_was_only_a_mention() -> None:
    assert numbers("Art. 4º Segue. ANEXO I Art. 5º Vigência.") == ["4", "5"]


def test_an_annex_that_runs_a_sequence_of_its_own_keeps_it() -> None:
    text = "Art. 32. Fim. ANEXO II REGULAMENTO GERAL Art. 101. Um. Art. 102. Dois."
    assert numbers(text) == ["32", "101", "102"]


def test_the_quote_closing_an_elided_line_does_not_hide_the_next_article() -> None:
    elided = '"........................ "'
    text = f"Art. 6 O art. 9 passa a vigorar assim: {elided} Art. 7 Os rendimentos."
    assert numbers(text) == ["6", "7"]


def test_a_quote_that_opens_after_a_line_of_dots_still_marks_a_quotation() -> None:
    quoted = '"Art. 191 - São (art. 47)."'
    text = f'de onde se destacam: {quoted} ................ " Art. 225 - Os tributos.'
    assert numbers(text) == []
