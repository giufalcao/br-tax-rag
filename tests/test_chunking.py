import pytest

from br_tax_rag.chunking import (
    CHUNKINGS,
    OVERLAP,
    SIZE,
    Article,
    Chunk,
    build_chunks,
    build_located_chunks,
    leaks,
    split_text,
)

TEXT = " ".join(f"palavra{n}" for n in range(1200))  # about 13 thousand characters, one line


def test_nothing_is_lost() -> None:
    spans = split_text(TEXT)
    rebuilt, done = "", 0
    for start, end in spans:
        assert start <= done  # no hole between one chunk and the next
        rebuilt += TEXT[done:end]
        done = end
    assert rebuilt == TEXT


def test_size_and_overlap() -> None:
    spans = split_text(TEXT)
    assert (SIZE, OVERLAP) == (2000, 200)
    assert all(SIZE - 20 <= end - start <= SIZE for start, end in spans[:-1])
    assert all(a[1] - b[0] == OVERLAP for a, b in zip(spans, spans[1:], strict=False))


def test_a_word_is_not_cut_at_the_end_of_a_chunk() -> None:
    assert all(TEXT[end - 1] == " " for _, end in split_text(TEXT)[:-1])


def test_text_without_spaces_is_still_cut() -> None:
    assert split_text("x" * 4500) == [(0, 2000), (1800, 3800), (3600, 4500)]


def test_short_and_blank_texts() -> None:
    assert split_text("Art. 1º Curto.") == [(0, 14)]
    assert split_text("  \n ") == []


def test_chunks_carry_their_document_and_articles() -> None:
    body = "x " * 1500
    chunks = build_chunks({"Lei nº 1": f"Art. 1º {body}Art. 2º Fim.", "vazio": " "})
    assert [(c.doc_id, c.articles) for c in chunks] == [
        ("Lei nº 1", ["1"]),
        ("Lei nº 1", ["1", "2"]),
    ]
    assert chunks[0].text.startswith("Art. 1º x")


@pytest.mark.parametrize(
    "name",
    ["Perguntas e Respostas IRPF 2024", "PERGUNTÃO IRPF", "perguntas-e-respostas"],
)
def test_the_receita_questions_and_answers_are_not_indexed(name: str) -> None:
    assert build_chunks({name: "Texto qualquer."}) == []


def test_an_answer_whole_inside_a_chunk_is_reported_however_it_is_spaced() -> None:
    chunks = [Chunk(doc_id="Lei nº 1", text="Diz a lei:  o limite é\nde R$ 10. Fim.", articles=[])]
    answers = {"001": "O limite é de R$ 10.", "002": "O limite é de R$ 11.", "003": "  "}
    assert leaks(answers, chunks) == [("001", "Lei nº 1")]


def test_articles_that_fit_share_a_chunk_and_none_is_cut() -> None:
    articles = [f"Art. {n}º " + "x " * 300 for n in range(1, 7)]  # about 600 characters each
    chunks = build_chunks({"Lei nº 1": "".join(articles)}, by_article=True)

    assert "".join(c.text for c in chunks) == "".join(articles)
    assert [c.articles for c in chunks] == [["1", "2", "3"], ["4", "5", "6"]]


def test_an_article_longer_than_the_limit_is_cut_alone_and_keeps_its_label() -> None:
    text = "Ementa. Art. 1º curto. Art. 2º " + "y " * 2000 + "Art. 3º fim."
    chunks = build_chunks({"Lei nº 1": text}, by_article=True)

    assert all(len(c.text) <= SIZE for c in chunks)
    assert chunks[0].articles == ["1"] and chunks[-1].articles == ["3"]
    assert [c.articles for c in chunks[1:-1]] == [["2"]] * (len(chunks) - 2)


def article(text: str, first: str, last: str, number: str, *units: str, caput: str = "") -> Article:
    return Article(
        start=text.index(first),
        end=text.index(last) + len(last),
        number=number,
        chapter="CAPÍTULO I",
        caput=caput,
        units=tuple((text.index(u), text.index(u) + len(u)) for u in units),
    )


PARAGRAPHS = [f"§ {n} " + "y " * 400 + f"fim{n}." for n in (1, 2, 3)]  # about 800 characters
LONG = "Art. 2º O caput do segundo.\n" + "\n".join(PARAGRAPHS)
PREAMBLE = "Preâmbulo " + "p " * 150
LAW = f"{PREAMBLE}\nCAPÍTULO I\nArt. 1º Curto.\nCAPÍTULO II\n{LONG}\nBrasília."
ARTICLES = {
    "Lei nº 1": [
        article(LAW, "Art. 1º", "Curto.", "1", caput="Curto."),
        article(LAW, "Art. 2º", "fim3.", "2", *PARAGRAPHS, caput="O caput do segundo."),
    ],
    "Parecer 2": [],
}
DOCUMENTS = {"Lei nº 1": LAW, "Parecer 2": "Um parecer sem artigos. " * 200}


def located(chunking: str) -> list[Chunk]:
    return build_located_chunks(DOCUMENTS, ARTICLES, chunking)


def bodies(chunks: list[Chunk]) -> list[str]:
    return [chunk.text[chunk.head :] for chunk in chunks]


@pytest.mark.parametrize("chunking", CHUNKINGS)
def test_every_chunk_knows_where_its_body_is(chunking: str) -> None:
    for chunk in located(chunking):
        assert chunk.start is not None
        assert DOCUMENTS[chunk.doc_id][chunk.start :].startswith(chunk.text[chunk.head :])


def test_fixed_windows_take_their_labels_from_the_structure() -> None:
    chunks = located("fixed")
    plain = build_chunks(DOCUMENTS)
    assert [c.text for c in chunks] == [c.text for c in plain]
    assert all(c.head == 0 for c in chunks)
    assert chunks[0].articles == ["1", "2"]
    assert chunks[1].articles == ["2"]


def test_a_header_gives_the_address_of_a_fixed_window() -> None:
    chunks = located("fixed-header")
    assert bodies(chunks) == bodies(located("fixed"))
    assert chunks[0].text.startswith("Lei nº 1 | CAPÍTULO I | art. 1, 2\nPreâmbulo")
    opinion = next(c for c in chunks if c.doc_id == "Parecer 2")
    assert opinion.text.startswith("Parecer 2\nUm parecer")


def test_one_article_per_chunk_and_a_long_one_cut_at_its_paragraphs() -> None:
    chunks = [c for c in located("one-article") if c.doc_id == "Lei nº 1"]
    assert [c.articles for c in chunks] == [[], ["1"], ["2"], ["2"]]
    preamble, first, opening, rest = chunks
    assert preamble.text.startswith("Lei nº 1\nPreâmbulo")
    # The short heading before an article and the short text after the last one stay with it.
    assert first.text == "Lei nº 1 | CAPÍTULO I | art. 1\nArt. 1º Curto."
    assert opening.text.startswith("Lei nº 1 | CAPÍTULO I | art. 2\nCAPÍTULO II\nArt. 2º O caput")
    assert rest.text.startswith("Lei nº 1 | CAPÍTULO I | art. 2\nO caput do segundo.\n§ 3")
    assert rest.text.endswith("Brasília.")
    assert all(len(body) <= SIZE for body in bodies(chunks))


def test_multi_adds_each_paragraph_on_its_own_under_the_caput() -> None:
    whole, multi = located("one-article"), located("multi")
    added = [c for c in multi if c not in whole]
    assert len(multi) == len(whole) + 3
    assert bodies(added) == PARAGRAPHS
    assert all(c.articles == ["2"] for c in added)
    assert added[0].text.startswith("Lei nº 1 | CAPÍTULO I | art. 2\nO caput do segundo.\n§ 1")


def test_a_very_long_caput_is_shortened_in_the_header() -> None:
    long = {"Lei nº 1": [ARTICLES["Lei nº 1"][1].model_copy(update={"caput": "c " * 1000})]}
    chunks = build_located_chunks({"Lei nº 1": LAW}, long, "multi")
    assert max(c.head for c in chunks) < 600


@pytest.mark.parametrize("chunking", CHUNKINGS)
def test_the_questions_and_answers_stay_out_of_every_arm(chunking: str) -> None:
    name = "Perguntas e Respostas IRPF 2024"
    assert build_located_chunks({name: "Texto."}, {name: []}, chunking) == []


def test_a_chunk_without_the_new_fields_is_saved_as_before() -> None:
    [chunk] = build_chunks({"Lei nº 1": "Art. 1º Curto."})
    assert chunk.model_dump() == {"doc_id": "Lei nº 1", "text": "Art. 1º Curto.", "articles": ["1"]}
