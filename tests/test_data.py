import json
from pathlib import Path

import pytest

from br_tax_rag import data
from br_tax_rag.data import DataFormatError, load_dataset


def test_loads_questions_and_documents(data_dir: Path) -> None:
    dataset = load_dataset(data_dir)
    first, second = dataset.questions
    assert first.id == "001"
    assert first.answer == "Texto."
    assert first.gold_docs == {"Lei nº 9.250"}
    assert first.gold_articles == {("Lei nº 9.250", a) for a in ("8", "10", "11")}
    assert first.links == ("002",)
    assert second.gold_docs == set()
    assert list(dataset.documents) == ["Lei nº 9.250"]


def test_identical_documents_become_one(data_dir: Path) -> None:
    dataset = load_dataset(data_dir)
    assert dataset.aliases == {"Lei nº 9.250, de 1995": "Lei nº 9.250"}


def test_reference_titles_and_dirty_links(data_dir: Path) -> None:
    path = data_dir / "questions_QA_2024_v1.1.json"
    raw = json.loads(path.read_text())
    raw[0]["all_formatted_references"]["Lei nº 9.250"][0]["título"] = "Lei do IR"
    raw[0]["linked_questions"] = ["2 (itens 3, 4 e 7)", 1]
    path.write_text(json.dumps(raw))
    dataset = load_dataset(data_dir)
    assert dataset.titles == {"Lei do IR": "Lei nº 9.250"}
    assert dataset.questions[0].links == ("002", "001")


@pytest.mark.parametrize(
    "content", ['[{"question_number": 1}]', '{"a": 1}', "<html>", '[{"question_number": "1"}]']
)
def test_bad_format_has_its_own_error(data_dir: Path, content: str) -> None:
    (data_dir / "questions_QA_2024_v1.1.json").write_text(content)
    with pytest.raises(DataFormatError):
        load_dataset(data_dir)


@pytest.mark.parametrize("field", ["question_number", "question_text"])
def test_wrong_field_type_is_a_format_error(data_dir: Path, field: str) -> None:
    path = data_dir / "questions_QA_2024_v1.1.json"
    raw = json.loads(path.read_text())
    raw[0][field] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(DataFormatError):
        load_dataset(data_dir)


def test_title_of_two_documents_names_none(data_dir: Path) -> None:
    path = data_dir / "questions_QA_2024_v1.1.json"
    raw = json.loads(path.read_text())
    reference = raw[0]["all_formatted_references"]["Lei nº 9.250"][0]
    other = {**reference, "file": "Lei nº 1.txt"}
    raw[0]["all_formatted_references"]["Lei nº 9.250"] = [reference, other]
    path.write_text(json.dumps(raw))
    assert load_dataset(data_dir).titles == {}


def test_bug_in_our_parsing_is_not_a_format_error(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bug(raw: str) -> list[str]:
        raise AttributeError("bug in article_ids")

    monkeypatch.setattr(data, "article_ids", bug)
    with pytest.raises(AttributeError):
        load_dataset(data_dir)


def test_link_without_a_number_is_a_format_error(data_dir: Path) -> None:
    path = data_dir / "questions_QA_2024_v1.1.json"
    raw = json.loads(path.read_text())
    raw[0]["linked_questions"] = ["ver acima"]
    path.write_text(json.dumps(raw))
    with pytest.raises(DataFormatError, match=r"0\.linked_questions\.0"):
        load_dataset(data_dir)
