from pathlib import Path

from br_tax_rag.data import load_dataset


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
