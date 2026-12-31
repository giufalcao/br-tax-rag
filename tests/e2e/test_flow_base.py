"""End to end: the states of the base system, through the real command and fake components.

Invented data only. No network, no model, no key.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from br_tax_rag.llm import CAP_USD

COMMAND = Path(sys.executable).with_name("br-tax-rag")
QUESTIONS = "questions_QA_2024_v1.1.json"
DOCUMENTS = "referred_legal_documents_QA_2024_v1.1.json"
LAW = "Lei nº 1.000"
# The fake model fails in the way the question names.
TEXTS = {
    "001": "Qual o limite inventado?",
    "002": "Pergunta MALFORMADA sobre o limite?",
    "003": "Pergunta RECUSADA sobre o limite?",
    "004": "Pergunta CORTADA sobre o limite?",
    "005": "Fora do desenvolvimento?",
}


def question(number: str) -> dict[str, Any]:
    reference = {"file": f"{LAW}.txt", "artigos": [{"artigo": "8º"}]}
    return {
        "question_number": number,
        "question_text": TEXTS[number],
        "answer_cleaned": ["O limite é R$ 100,00."],
        "all_formatted_references": {LAW: [reference]},
        "linked_questions": [],
    }


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    documents = [{"filename": f"{LAW}.txt", "filedata": "Art. 8º Texto inventado."}]
    (tmp_path / "data" / "raw" / DOCUMENTS).write_text(json.dumps(documents))
    questions = [question(number) for number in TEXTS]
    (tmp_path / "data" / "raw" / QUESTIONS).write_text(json.dumps(questions))
    split = {"dev": ["001", "002", "003", "004"], "test": ["005"]}
    (tmp_path / "configs" / "split.json").write_text(json.dumps(split))
    return tmp_path


def run(workdir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(COMMAND), *args],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin"},  # no key can reach the run
    )


def ok(workdir: Path, *args: str) -> str:
    result = run(workdir, *args)
    assert result.returncode == 0, result.stderr
    return result.stdout


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def spent(workdir: Path) -> float:
    return float(json.loads((workdir / "data" / "spend-fake.json").read_text())["spent_usd"])


def test_from_index_to_both_answers_measured(workdir: Path) -> None:
    ok(workdir, "index", "--embedder", "fake")  # indexed
    ok(workdir, "retrieve")
    ok(workdir, "evaluate", "data/predictions-dev.jsonl")  # search_scored

    estimate = ok(workdir, "estimate", "--model", "fake")  # waiting
    assert "closed-book | 4 | 0 |" in estimate and "rag | 4 | 0 |" in estimate
    assert f"cap US$ {CAP_USD:g}" in estimate
    assert not (workdir / "data" / "spend-fake.json").exists()  # estimating spends nothing

    for mode, flags in (("closed-book", ["--closed-book"]), ("rag", [])):
        printed = ok(workdir, "answer", "--mode", mode, "--model", "fake")
        assert "4 calls, 0 from cache" in printed
        assert "failed: incomplete 1, malformed 1, refusal 1" in printed
        ok(workdir, "evaluate", f"data/predictions-{mode}-dev.jsonl", *flags)  # dev_scored
        answers = rows(workdir / "data" / f"predictions-{mode}-dev.jsonl")
        assert [bool(a["answer"]) for a in answers] == [True, False, False, False]
        assert all(a["cost_usd"] > 0 for a in answers)
    assert rows(workdir / "data" / "predictions-rag-dev.jsonl")[0]["citations"] == [
        {"doc_id": LAW, "article": "8"}
    ]

    before = spent(workdir)
    assert "0 calls, 4 from cache" in ok(workdir, "answer", "--mode", "rag", "--model", "fake")
    assert spent(workdir) == before


def test_a_first_batch_is_limited_and_the_estimate_learns_from_it(workdir: Path) -> None:
    ok(workdir, "index", "--embedder", "fake")
    printed = ok(workdir, "answer", "--mode", "rag", "--model", "fake", "--limit", "1")
    assert "1 calls, 0 from cache" in printed and "mean US$" in printed
    estimate = ok(workdir, "estimate", "--model", "fake", "--mode", "rag")
    assert "rag | 4 | 1 |" in estimate and "closed-book |" not in estimate
    assert "measured on 1 reply" in estimate


def test_at_the_cap_it_stops_before_calling(workdir: Path) -> None:
    ledger = workdir / "data" / "spend-fake.json"
    ledger.write_text(json.dumps({"spent_usd": CAP_USD}))
    result = run(workdir, "answer", "--mode", "closed-book", "--model", "fake")
    assert result.returncode == 1
    assert "error: BudgetExceeded" in result.stderr
    assert (workdir / "data" / "predictions-closed-book-dev.jsonl").read_text() == ""
    assert spent(workdir) == CAP_USD


@pytest.mark.parametrize("command", [["estimate"], ["answer", "--mode", "closed-book"]])
def test_the_test_split_needs_a_milestone(workdir: Path, command: list[str]) -> None:
    result = run(workdir, *command, "--split", "test", "--model", "fake")
    assert result.returncode == 2
    assert "--milestone" in result.stderr


def test_without_a_key_the_real_model_stops_with_a_message(workdir: Path) -> None:
    result = run(workdir, "answer", "--mode", "closed-book", "--limit", "1")
    assert result.returncode == 1
    assert "error: LlmError" in result.stderr
    assert "Traceback" not in result.stderr
