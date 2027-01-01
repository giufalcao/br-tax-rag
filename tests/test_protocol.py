"""Copied answers in the report, search without the quoting documents, and provenance."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from br_tax_rag import provenance
from br_tax_rag import cli
from br_tax_rag.data import Dataset, Question
from br_tax_rag.index import Index
from br_tax_rag.predictions import Prediction
from br_tax_rag.report import evaluate

ROOT = Path(__file__).parent.parent


@pytest.fixture
def where(v2_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A v2 dataset with one quoting ruling, indexed; question 001 is the development one."""
    monkeypatch.chdir(ROOT)
    rows = v2_dir / "dataset" / "documents.jsonl"
    row = json.loads(rows.read_text(encoding="utf-8").splitlines()[-1])
    row |= {"document_id": "sc_1", "number": None, "v1_files": [], "title": "Consulta 1"}
    row["lexml_file"] = "lexml/sc_1.xml"
    rows.write_text(rows.read_text(encoding="utf-8") + json.dumps(row) + "\n", encoding="utf-8")
    (v2_dir / "lexml" / "sc_1.xml").write_text(
        "<LexML><p>Pergunta 001? Ver o Perguntão.</p></LexML>", encoding="utf-8"
    )
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["001"], "test": ["002"]}))
    found = ["--dataset", "v2", "--data", str(v2_dir), "--split-file", str(split)]
    cli.main(["index", *found, "--index", str(tmp_path / "index"), "--embedder", "fake"])
    return found


def retrieve(where: list[str], tmp_path: Path, name: str, *more: str) -> Path:
    out = tmp_path / f"{name}.jsonl"
    cli.main(["retrieve", *where, "--index", str(tmp_path / "index"), "--out", str(out), *more])
    return out


def sidecar(predictions: Path) -> Any:
    return json.loads(predictions.with_suffix(".provenance.json").read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_docs(predictions: Path) -> set[str]:
    return {r["doc_id"] for r in json.loads(predictions.read_text())["retrieved"]}


def test_search_without_the_documents_that_quote_the_manual(
    where: list[str], tmp_path: Path
) -> None:
    with_them = retrieve(where, tmp_path, "with")
    without = retrieve(where, tmp_path, "without", "--exclude-quoting")

    assert "Consulta 1" in read_docs(with_them)
    assert read_docs(without) == read_docs(with_them) - {"Consulta 1"}
    assert sidecar(without)["search"]["exclude_quoting"] is True


def test_retrieve_says_how_the_predictions_were_produced(where: list[str], tmp_path: Path) -> None:
    found = sidecar(retrieve(where, tmp_path, "p", "--depth", "3", "--search", "dense"))

    assert found["index"] == {
        "chunking": "fixed",
        "embedder": "fake",
        "chunks": len(Index.load(tmp_path / "index").chunks),
        "chunks_sha256": sha256(tmp_path / "index" / "chunks.json"),
    }
    assert found["search"] == {
        "search": "dense",
        "rerank": "fake",
        "candidates": 20,
        "depth": 3,
        "exclude_quoting": False,
    }
    manifest = sha256(ROOT / "configs" / "data_v2.json")
    assert found["dataset"] == {"id": "v2", "manifest_sha256": manifest}
    assert set(found["code"]) == {"commit", "dirty"}
    assert "model" not in found


def test_answer_also_says_the_model_and_the_prompts(
    where: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "CACHE", tmp_path / "cache")
    monkeypatch.setitem(cli.LEDGERS, "fake", tmp_path / "spend.json")
    hashes = {}
    for mode in ("closed-book", "rag"):
        out = tmp_path / f"{mode}.jsonl"
        cli.main(
            ["answer", *where, "--index", str(tmp_path / "index"), "--out", str(out)]
            + ["--model", "fake", "--mode", mode]
        )
        found = sidecar(out)
        assert found["model"]["name"] == "fake"
        assert found["model"]["mode"] == mode
        assert (found["index"] is None) == (mode == "closed-book")
        hashes[mode] = found["model"]["prompt_sha256"]
    assert hashes["rag"] != hashes["closed-book"]


def test_the_metrics_without_leak_drop_leaked_and_unreviewed_questions() -> None:
    questions = [
        Question(id=i, text="?", answer="sim", gold_docs=set(), gold_articles=set(), links=())
        for i in ("001", "002", "003", "004")
    ]
    predictions = {
        q.id: Prediction(question_id=q.id, retrieved=[], answer="sim", citations=[])
        for q in questions
    }
    labels = {"001": "clean", "002": "leak", "003": "unreviewed", "004": "law"}

    found = evaluate(
        Dataset(questions=questions, documents={}, aliases={}),
        predictions,
        ids=list(labels),
        other_ids=[],
        copy=labels,
        copy_25=labels | {"001": "unreviewed"},
    )

    assert found["metrics"]["rouge_l"]["n"] == 4
    assert found["metrics_without_leak"]["rouge_l"]["n"] == 2
    assert found["metrics_without_leak_25"]["rouge_l"]["n"] == 1


def test_the_v2_report_puts_the_copy_labels_and_the_provenance(
    where: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions = retrieve(where, tmp_path, "p")
    report = tmp_path / "report.json"
    capsys.readouterr()
    cli.main(["evaluate", str(predictions), *where, "--out", str(report)])
    printed = capsys.readouterr().out
    first = report.read_bytes()
    cli.main(["evaluate", str(predictions), *where, "--out", str(report)])

    assert report.read_bytes() == first
    found = json.loads(first)
    assert found["copy_counts"] == {
        "clean": 1,
        "law": 0,
        "source": 0,
        "leak": 0,
        "unreviewed": 0,
    }
    assert found["metrics_without_leak"] == found["metrics"]
    assert found["metrics_without_leak_25"] == found["metrics"]
    assert found["slices"]["copy"]["clean"]["metrics"] == found["metrics"]
    assert found["per_question"][0]["copy"] == "clean"
    assert printed.startswith("| metric without leak and unreviewed |")
    produced = found["produced_by"]
    assert produced["predictions_sha256"] == sha256(predictions)
    assert produced["run"] == sidecar(predictions)
    assert produced["label_version"] == 1


def script(tmp_path: Path, where: list[str], command: str) -> subprocess.CompletedProcess[str]:
    env = os.environ | {"DATA": where[3], "SPLIT_FILE": where[5], "BR_TAX_RAG": command}
    return subprocess.run(
        ["sh", str(ROOT / "scripts" / "reproduce-search.sh"), str(tmp_path / "index")],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_the_reproduction_script_passes_on_equal_reports(where: list[str], tmp_path: Path) -> None:
    done = script(tmp_path, where, str(Path(sys.executable).parent / "br-tax-rag"))

    assert done.returncode == 0, done.stderr
    assert "identical" in done.stdout


def test_the_reproduction_script_fails_on_different_reports(
    where: list[str], tmp_path: Path
) -> None:
    # Stands for a search that does not repeat itself: each report holds its own path.
    fake = tmp_path / "unstable"
    fake.write_text(
        '#!/bin/sh\nif [ "$1" = evaluate ]; then for last; do :; done; echo "$last" > "$last"; fi\n'
    )
    fake.chmod(0o755)

    done = script(tmp_path, where, str(fake))

    assert done.returncode == 1
    assert "differ" in done.stderr


def test_an_image_without_git_says_the_commit_it_was_built_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provenance, "_git", lambda *args: None)
    monkeypatch.setenv("BR_TAX_RAG_COMMIT", "abc123")
    assert provenance.code_version() == {"commit": "abc123", "dirty": None}
    monkeypatch.setenv("BR_TAX_RAG_COMMIT", "")
    assert provenance.code_version() == {"commit": None, "dirty": None}
