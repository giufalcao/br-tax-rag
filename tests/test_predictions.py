import json
from pathlib import Path

import pytest

from br_tax_rag.predictions import InvalidPredictions, load_predictions


def write(tmp_path: Path, *lines: object) -> Path:
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines))
    return path


ROW = {
    "question_id": "001",
    "retrieved": [{"doc_id": "Lei", "articles": ["8"], "score": 0.5, "in_context": True}],
    "answer": "Sim.",
    "citations": [{"doc_id": "Lei"}],
}


def test_reads_rows(tmp_path: Path) -> None:
    rows = load_predictions(write(tmp_path, ROW), known_ids={"001"})
    assert rows["001"].retrieved[0].in_context
    assert rows["001"].citations[0].article is None
    assert rows["001"].cost_usd == 0


def test_a_chunk_names_a_list_of_articles(tmp_path: Path) -> None:
    item = {"doc_id": "Lei", "score": 1, "in_context": True}
    row = {**ROW, "retrieved": [{**item, "articles": ["8", "9"]}, item]}
    retrieved = load_predictions(write(tmp_path, row), known_ids={"001"})["001"].retrieved
    assert [r.articles for r in retrieved] == [["8", "9"], []]


def test_the_single_article_of_a_chunk_is_rejected(tmp_path: Path) -> None:
    item = {"doc_id": "Lei", "article": "8", "score": 1, "in_context": True}
    with pytest.raises(InvalidPredictions, match="article"):
        load_predictions(write(tmp_path, {**ROW, "retrieved": [item]}), known_ids={"001"})


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ("not json", "line 2"),
        ({"question_id": "002"}, "line 2"),
        (ROW, "line 2: duplicate"),
        ({**ROW, "question_id": "999"}, "line 2: unknown"),
    ],
)
def test_rejects_bad_rows_with_line_number(tmp_path: Path, second: object, message: str) -> None:
    with pytest.raises(InvalidPredictions, match=message):
        load_predictions(write(tmp_path, ROW, second), known_ids={"001", "002"})


def test_line_separators_inside_strings_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    row = {**ROW, "answer": "a\u2028b\x85c"}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_predictions(path, known_ids={"001"})["001"].answer == "a\u2028b\x85c"


@pytest.mark.parametrize("field", ["cost_usd", "latency_ms"])
def test_rejects_infinity(tmp_path: Path, field: str) -> None:
    with pytest.raises(InvalidPredictions):
        load_predictions(write(tmp_path, {**ROW, field: float("inf")}), known_ids={"001"})
