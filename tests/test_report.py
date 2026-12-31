import json
from pathlib import Path

import pytest

from br_tax_rag.cli import main
from br_tax_rag.data import Dataset, Question
from br_tax_rag.predictions import Citation, Prediction, Retrieved
from br_tax_rag.report import MissingPredictions, evaluate

GOLD = Question(
    id="001",
    theme="T",
    text="?",
    answer="O limite é R$ 100,00.",
    gold_docs={"Lei nº 1"},
    gold_articles={("Lei nº 1", "8")},
    links=("002",),
)
NO_REFERENCE = Question(
    id="002", theme="T", text="?", answer="Sim.", gold_docs=set(), gold_articles=set(), links=()
)
DATASET = Dataset(
    questions=[GOLD, NO_REFERENCE],
    documents={"Lei nº 1": "x", "Lei nº 2": "y"},
    aliases={},
)
PERFECT = {
    "001": Prediction(
        question_id="001",
        retrieved=[Retrieved(doc_id="Lei nº 1", article="8º", score=1, in_context=True)],
        answer="O limite é R$ 100.",
        citations=[Citation(doc_id="Lei 1", article="8")],
        cost_usd=0.5,
        latency_ms=10,
    ),
    "002": Prediction(question_id="002", retrieved=[], answer="Sim.", citations=[]),
}


def test_perfect_answers_score_one() -> None:
    report = evaluate(DATASET, PERFECT, ids=["001", "002"], other_ids=[])
    metrics = report["metrics"]
    assert {k: v["mean"] for k, v in metrics.items()} == {k: 1.0 for k in metrics}
    assert metrics["doc_recall@5"]["n"] == 1
    assert report["errors"] == {}
    assert report["excluded_without_reference"] == 1
    assert report["cost"]["total_usd"] == 0.5


def test_empty_answers_score_zero_and_are_classified() -> None:
    empty = {
        i: Prediction(question_id=i, retrieved=[], answer="", citations=[]) for i in PERFECT
    }
    empty["001"] = Prediction(
        question_id="001",
        retrieved=[Retrieved(doc_id="Lei nº 2", score=1, in_context=True)],
        answer="",
        citations=[],
    )
    report = evaluate(DATASET, empty, ids=["001", "002"], other_ids=[])
    assert report["metrics"]["doc_f1"]["mean"] == 0
    assert report["metrics"]["values_recall"]["mean"] == 0
    assert "article_recall@5" not in report["metrics"]
    assert report["errors"] == {
        "generation.empty": {"primary": 1, "any": 2},
        "retrieval.doc_missed": {"primary": 1, "any": 1},
    }
    assert report["funnel"]["retrieved"] == {"passed": 0, "of": 1}


def test_closed_book_has_no_retrieval_metrics_and_flags_invented_laws() -> None:
    closed = dict(PERFECT)
    closed["001"] = Prediction(
        question_id="001",
        retrieved=[],
        answer="R$ 100",
        citations=[Citation(doc_id="Lei nº 999")],
    )
    report = evaluate(DATASET, closed, ids=["001", "002"], other_ids=[])
    assert "doc_recall@5" not in report["metrics"]
    assert report["errors"]["citation.invented"]["primary"] == 1


def test_slices_separate_linked_questions() -> None:
    report = evaluate(DATASET, PERFECT, ids=["001"], other_ids=["002"])
    assert report["slices"]["link"]["linked"]["n"] == 1


def test_missing_prediction_is_an_error() -> None:
    with pytest.raises(MissingPredictions, match="002"):
        evaluate(DATASET, {"001": PERFECT["001"]}, ids=["001", "002"], other_ids=[])


def test_command_writes_the_same_report_twice(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["001"], "test": ["002"]}))
    rows = tmp_path / "p.jsonl"
    rows.write_text(
        json.dumps({"question_id": "001", "retrieved": [], "answer": "a", "citations": []})
    )
    args = ["evaluate", str(rows), "--data", str(data_dir), "--split-file", str(split)]
    for name in ("a.json", "b.json"):
        main([*args, "--split", "dev", "--out", str(tmp_path / name)])
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert "doc_f1" in capsys.readouterr().out


def test_test_split_needs_a_milestone(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["evaluate", "p.jsonl", "--split", "test", "--data", str(data_dir)])
