from pathlib import Path

import pytest
from conftest import LAW, doc, write_v2

from br_tax_rag.chunking import headings
from br_tax_rag.data import DataFormatError
from br_tax_rag.data_v2 import load_v2
from br_tax_rag.normalize import LawResolver


def test_documents_take_the_v1_name_only_when_its_number_matches(v2_dir: Path) -> None:
    dataset, _ = load_v2(v2_dir)
    assert set(dataset.documents) == {
        "Lei nº 9.250",
        "Medida Provisória nº 2.158",
        "Acordo Brasil-Alemanha",
    }
    assert dataset.aliases == {"Lei nº 9.250, de 1995": "Lei nº 9.250"}


def test_the_citations_resolve_to_their_documents(v2_dir: Path) -> None:
    dataset, _ = load_v2(v2_dir)
    resolver = LawResolver(dataset.documents, dataset.aliases, dataset.titles)
    assert resolver.resolve("Lei nº 9.250, de 26 de dezembro de 1995") == "Lei nº 9.250"
    measure = "Medida Provisória nº 2.158-35, de 2001"
    assert resolver.resolve(measure) == "Medida Provisória nº 2.158"


def test_questions_and_their_gold(v2_dir: Path) -> None:
    dataset, _ = load_v2(v2_dir)
    first, second = dataset.questions
    assert (first.id, first.text, first.answer) == ("001", "Pergunta 001?", "Resposta.")
    assert first.links == ("002",)
    assert first.gold_docs == {"Lei nº 9.250", "Acordo Brasil-Alemanha"}
    assert first.gold_articles == {("Lei nº 9.250", "1"), ("Lei nº 9.250", "1-A")}
    assert second.gold_articles == {("Medida Provisória nº 2.158", "2")}


def test_the_articles_come_from_the_structure_of_the_law_and_its_annex(v2_dir: Path) -> None:
    dataset, articles = load_v2(v2_dir)
    text = dataset.documents["Lei nº 9.250"]
    first, second, annexed = articles["Lei nº 9.250"]
    assert [a.number for a in (first, second, annexed)] == ["1", "1-A", "1"]
    assert text[first.start : first.end] == (
        "Art. 1º\nO imposto incide:\nI -\nsobre a renda;\n§ 1º\nSalvo exceção."
    )
    assert first.caput == "O imposto incide:"
    assert first.chapter == "CAPÍTULO I DAS REGRAS"
    assert [text[a:b].split("\n")[0] for a, b in first.units] == ["I -", "§ 1º"]
    assert "Art. 99" in text[second.start : second.end]  # quoted text stays, unlabelled
    assert second.caput == "Altera outra lei:"
    assert "metadado" not in text
    assert annexed.chapter == ""
    assert text[annexed.start : annexed.end].endswith("Do anexo.")


def test_text_between_articles_carries_no_label(v2_dir: Path) -> None:
    _, articles = load_v2(v2_dir)
    first, second, annexed = articles["Lei nº 9.250"]
    assert headings(articles["Lei nº 9.250"]) == [
        (first.start, "1"),
        (first.end, None),
        (second.start, "1-A"),
        (second.end, None),
        (annexed.start, "1"),
        (annexed.end, None),
    ]


@pytest.mark.parametrize(
    "content",
    ['<!DOCTYPE x [<!ENTITY a "aaaa">]><LexML>&a;</LexML>', "<LexML><p></LexML>"],
    ids=["dtd", "broken"],
)
def test_untrusted_xml_with_a_dtd_or_broken_is_refused(v2_dir: Path, content: str) -> None:
    (v2_dir / "lexml" / "lei_9250.xml").write_text(content, encoding="utf-8")
    with pytest.raises(DataFormatError, match="lei_9250.xml"):
        load_v2(v2_dir)


def test_a_file_outside_the_dataset_is_refused(tmp_path: Path) -> None:
    outside = doc("x", "1", [])
    (tmp_path / "data").mkdir()
    directory = write_v2(tmp_path / "data", [outside], [])
    rows = directory / "dataset" / "documents.jsonl"
    rows.write_text(rows.read_text().replace("lexml/x.xml", "../secret.xml"))
    (tmp_path / "secret.xml").write_text(LAW)
    with pytest.raises(DataFormatError, match="outside"):
        load_v2(directory)


def test_a_bad_line_names_the_file_and_the_line(v2_dir: Path) -> None:
    rows = v2_dir / "dataset" / "questions.jsonl"
    rows.write_text(rows.read_text() + "{}\n")
    with pytest.raises(DataFormatError, match=r"questions.jsonl: line 3"):
        load_v2(v2_dir)


def test_two_documents_cannot_share_a_name(tmp_path: Path) -> None:
    same = [doc(name, "1", ["Lei nº 1.txt"]) for name in ("a", "b")]
    with pytest.raises(DataFormatError, match="Lei nº 1"):
        load_v2(write_v2(tmp_path, same, []))
