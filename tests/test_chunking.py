import pytest

from br_tax_rag.chunking import OVERLAP, SIZE, Chunk, build_chunks, leaks, split_text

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
