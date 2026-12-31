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
    "retrieved": [{"doc_id": "Lei", "article": "8", "score": 0.5, "in_context": True}],
    "answer": "Sim.",
    "citations": [{"doc_id": "Lei"}],
}


def test_reads_rows(tmp_path: Path) -> None:
    rows = load_predictions(write(tmp_path, ROW), known_ids={"001"})
    assert rows["001"].retrieved[0].in_context
    assert rows["001"].citations[0].article is None
    assert rows["001"].cost_usd == 0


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
