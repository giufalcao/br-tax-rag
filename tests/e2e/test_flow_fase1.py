"""End to end: the transitions of docs/design/fase1.statemachine.json, through the real command.

Invented data only. Downloads use file:// URLs, so no test touches the network or data/raw.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

COMMAND = Path(sys.executable).with_name("br-tax-rag")
QUESTIONS = "questions_QA_2024_v1.1.json"
DOCUMENTS = "referred_legal_documents_QA_2024_v1.1.json"
LAW = "Lei nº 1.000"
IDS = [f"{n:03}" for n in range(1, 9)]


def run(workdir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """The installed command, started in workdir: it reads configs/ and data/ from there."""
    return subprocess.run(
        [str(COMMAND), *args], cwd=workdir, capture_output=True, text=True, timeout=60
    )


def question(number: str) -> dict[str, Any]:
    """The first four questions have a gold reference, the other four do not."""
    reference = {"file": f"{LAW}.txt", "artigos": [{"artigo": "8º"}]}
    return {
        "question_number": number,
        "question_summary": "TEMA",
        "question_text": f"Pergunta {number}?",
        "answer_cleaned": ["O limite é R$ 100,00."],
        "all_formatted_references": {LAW: [reference]} if number <= "004" else {},
        "linked_questions": [],
    }


def dataset_files() -> dict[str, str]:
    return {
        QUESTIONS: json.dumps([question(i) for i in IDS]),
        DOCUMENTS: json.dumps([{"filename": f"{LAW}.txt", "filedata": "Art. 8º Texto."}]),
    }


def publish(workdir: Path, files: dict[str, str], missing: str | None = None) -> None:
    """A local "server" plus the manifest that pins the hash of each file."""
    remote, configs = workdir / "remote", workdir / "configs"
    remote.mkdir()
    configs.mkdir()
    hashes = {}
    for name, content in files.items():
        hashes[name] = hashlib.sha256(content.encode()).hexdigest()
        if name != missing:
            (remote / name).write_bytes(content.encode())
    manifest = {"base_url": remote.as_uri(), "files": hashes}
    (configs / "data.json").write_text(json.dumps(manifest))


def downloaded(workdir: Path) -> list[str]:
    return sorted(p.name for p in (workdir / "data" / "raw").iterdir())


def prediction(question_id: str) -> str:
    row = {
        "question_id": question_id,
        "retrieved": [{"doc_id": LAW, "articles": ["8º"], "score": 1.0, "in_context": True}],
        "answer": "O limite é R$ 100,00.",
        "citations": [{"doc_id": LAW, "article": "8"}],
    }
    return json.dumps(row)


@pytest.fixture
def split_workdir(tmp_path: Path) -> Path:
    """A working directory that reached the split state through the command itself."""
    publish(tmp_path, dataset_files())
    for command in ("download", "split"):
        result = run(tmp_path, command)
        assert result.returncode == 0, result.stderr
    return tmp_path


def split_of(workdir: Path) -> dict[str, list[str]]:
    content: dict[str, list[str]] = json.loads((workdir / "configs" / "split.json").read_text())
    return content


def write_predictions(workdir: Path, lines: list[str]) -> None:
    (workdir / "preds.jsonl").write_text("".join(f"{line}\n" for line in lines))


def test_fase1_from_empty_to_scored_writes_data_split_and_report(tmp_path: Path) -> None:
    publish(tmp_path, dataset_files())

    # empty -> data
    fetched = run(tmp_path, "download")
    assert fetched.returncode == 0, fetched.stderr
    assert QUESTIONS in fetched.stdout and DOCUMENTS in fetched.stdout
    assert downloaded(tmp_path) == sorted([QUESTIONS, DOCUMENTS])

    # data -> split
    divided = run(tmp_path, "split")
    assert divided.returncode == 0, divided.stderr
    assert divided.stdout.strip() == "{'dev': 6, 'test': 2}"
    split = split_of(tmp_path)
    assert sorted(split["dev"] + split["test"]) == IDS

    # the split is frozen: running again refuses and keeps the file
    frozen = (tmp_path / "configs" / "split.json").read_bytes()
    again = run(tmp_path, "split")
    assert again.returncode == 2
    assert "the split is frozen" in again.stderr
    assert (tmp_path / "configs" / "split.json").read_bytes() == frozen

    # preds -> scored
    write_predictions(tmp_path, [prediction(i) for i in split["dev"]])
    scored = run(tmp_path, "evaluate", "preds.jsonl")
    assert scored.returncode == 0, scored.stderr
    assert "6 questions" in scored.stdout and "| doc_f1 | 1.0000 |" in scored.stdout
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["split"] == "dev"
    assert [row["id"] for row in report["per_question"]] == split["dev"]


def test_fase1_download_of_unreachable_file_stops_without_data(tmp_path: Path) -> None:
    publish(tmp_path, dataset_files(), missing=QUESTIONS)

    result = run(tmp_path, "download")

    assert result.returncode != 0
    assert "URLError" in result.stderr and QUESTIONS in result.stderr
    assert downloaded(tmp_path) == []


def test_fase1_download_with_different_hash_stops_and_discards_the_file(tmp_path: Path) -> None:
    publish(tmp_path, dataset_files())
    (tmp_path / "remote" / QUESTIONS).write_text("[]")

    result = run(tmp_path, "download")

    assert result.returncode != 0
    assert f"HashMismatch: {QUESTIONS}" in result.stderr
    assert downloaded(tmp_path) == []  # neither the file nor its .part


@pytest.mark.parametrize(
    ("content", "error"),
    [
        pytest.param('[{"question_number": "001"}]', "Field required", id="missing_field"),
        pytest.param("<html>not found</html>", "Invalid JSON", id="not_json"),
        pytest.param('[{"question_number": 1}]', "valid string", id="wrong_type"),
        pytest.param('{"a": 1}', "valid array", id="object_for_list"),
    ],
)
def test_fase1_split_of_unexpected_format_stops_without_split_file(
    tmp_path: Path, content: str, error: str
) -> None:
    publish(tmp_path, {**dataset_files(), QUESTIONS: content})
    fetched = run(tmp_path, "download")
    assert fetched.returncode == 0, fetched.stderr  # the hash matches: the data state is reached

    result = run(tmp_path, "split")

    assert result.returncode != 0
    assert result.stderr.startswith("error: DataFormatError: ")
    assert error in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "configs" / "split.json").exists()


def test_fase1_evaluate_invalid_predictions_stops_at_the_line_then_recovers(
    split_workdir: Path,
) -> None:
    dev = split_of(split_workdir)["dev"]
    lines = [prediction(i) for i in dev]
    write_predictions(split_workdir, [lines[0], '{"question_id": 1}', *lines[1:]])

    result = run(split_workdir, "evaluate", "preds.jsonl")

    assert result.returncode != 0
    assert "InvalidPredictions: line 2:" in result.stderr
    assert not (split_workdir / "report.json").exists()

    write_predictions(split_workdir, lines)  # fix the file and run again
    fixed = run(split_workdir, "evaluate", "preds.jsonl")
    assert fixed.returncode == 0, fixed.stderr
    assert (split_workdir / "report.json").exists()


def test_fase1_evaluate_missing_predictions_stops_without_report(split_workdir: Path) -> None:
    dev = split_of(split_workdir)["dev"]
    write_predictions(split_workdir, [prediction(i) for i in dev[1:]])

    result = run(split_workdir, "evaluate", "preds.jsonl")

    assert result.returncode != 0
    assert "MissingPredictions: 1 questions without a prediction" in result.stderr
    assert dev[0] in result.stderr
    assert not (split_workdir / "report.json").exists()


def test_fase1_evaluate_test_split_without_milestone_stops_without_report(
    split_workdir: Path,
) -> None:
    write_predictions(split_workdir, [prediction(i) for i in split_of(split_workdir)["test"]])

    result = run(split_workdir, "evaluate", "preds.jsonl", "--split", "test")

    assert result.returncode == 2
    assert "the test split needs --milestone" in result.stderr
    assert not (split_workdir / "report.json").exists()


def test_fase1_stopping_prints_one_line_not_a_traceback(split_workdir: Path) -> None:
    write_predictions(split_workdir, ["not json"])

    result = run(split_workdir, "evaluate", "preds.jsonl")

    assert result.returncode == 1
    assert result.stderr.startswith("error: InvalidPredictions: line 1:")
    assert "Traceback" not in result.stderr


def test_fase1_milestone_is_baseline_or_final(split_workdir: Path) -> None:
    result = run(
        split_workdir, "evaluate", "preds.jsonl", "--split", "test", "--milestone", "curious"
    )

    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_fase1_verbose_shows_the_traceback(split_workdir: Path) -> None:
    write_predictions(split_workdir, ["not json"])

    result = run(split_workdir, "evaluate", "preds.jsonl", "--verbose")

    assert result.returncode == 1
    assert "Traceback" in result.stderr


def test_fase1_closed_book_is_explicit(split_workdir: Path) -> None:
    dev = split_of(split_workdir)["dev"]
    write_predictions(split_workdir, [prediction(i) for i in dev])
    rejected = run(split_workdir, "evaluate", "preds.jsonl", "--closed-book")
    assert rejected.returncode == 1
    assert rejected.stderr.startswith("error: InvalidPredictions: ")
    assert not (split_workdir / "report.json").exists()

    empty = [json.dumps({**json.loads(prediction(i)), "retrieved": []}) for i in dev]
    write_predictions(split_workdir, empty)
    scored = run(split_workdir, "evaluate", "preds.jsonl", "--closed-book")
    assert scored.returncode == 0, scored.stderr
    assert (
        "mode: closed_book" in scored.stdout
        and "doc_recall@5" not in scored.stdout.split("| slice |")[0]
    )
    assert json.loads((split_workdir / "report.json").read_text())["mode"] == "closed_book"
