import json
from pathlib import Path

import numpy as np
import pytest

from br_tax_rag import cli
from br_tax_rag.chunking import Chunk
from br_tax_rag.index import Index
from br_tax_rag.rerank import CANDIDATES, FakeReranker


def test_a_programming_bug_keeps_its_traceback(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bug(*args: object, **kwargs: object) -> None:
        raise KeyError("bug in scoring")

    monkeypatch.setattr(cli, "evaluate", bug)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["001"], "test": ["002"]}))
    rows = tmp_path / "p.jsonl"
    rows.write_text("")
    with pytest.raises(KeyError):
        cli.main(["evaluate", str(rows), "--data", str(data_dir), "--split-file", str(split)])


def test_bad_split_file_is_a_one_line_stop(data_dir: Path, tmp_path: Path) -> None:
    split = tmp_path / "split.json"
    split.write_text("[]")
    with pytest.raises(SystemExit) as stop:
        cli.main(["evaluate", "p.jsonl", "--data", str(data_dir), "--split-file", str(split)])
    assert stop.value.code == 1


def run_index(data_dir: Path, tmp_path: Path) -> list[str]:
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["001"], "test": ["002"]}))
    where = ["--data", str(data_dir), "--split-file", str(split)]
    cli.main(["index", *where, "--index", str(tmp_path / "index"), "--embedder", "fake"])
    return [*where, "--index", str(tmp_path / "index")]


def test_index_then_retrieve_writes_what_evaluate_accepts(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    where = run_index(data_dir, tmp_path)
    indexed = capsys.readouterr()
    assert "1 chunks from 1 documents, 0 without article" in indexed.out
    assert "leakage: 2 questions" in indexed.err  # "Texto." is whole inside the law
    rows = tmp_path / "rows.jsonl"
    cli.main(["retrieve", *where, "--out", str(rows)])
    assert [json.loads(line)["question_id"] for line in rows.read_text().splitlines()] == ["001"]
    report = tmp_path / "report.json"
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"overlap_words": 13, "questions": {}}))
    cli.main(
        ["evaluate", str(rows), *where[:4], "--leak-review", str(review), "--out", str(report)]
    )
    written = json.loads(report.read_text())
    assert written["metrics"]["doc_recall@5"]["mean"] == 1.0
    assert written["copy_counts"]["clean"] == 1  # v1 gets the same labels as v2
    assert written["produced_by"]["predictions_sha256"]


def test_retrieving_the_test_split_needs_a_milestone(data_dir: Path, tmp_path: Path) -> None:
    where = run_index(data_dir, tmp_path)
    rows = tmp_path / "rows.jsonl"
    with pytest.raises(SystemExit) as stop:
        cli.main(["retrieve", *where, "--split", "test", "--out", str(rows)])
    assert stop.value.code == 2
    assert not rows.exists()


def test_retrieve_without_an_index_is_a_one_line_stop(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["001"], "test": ["002"]}))
    with pytest.raises(SystemExit) as stop:
        cli.main(
            ["retrieve", "--data", str(data_dir), "--split-file", str(split)]
            + ["--index", str(tmp_path / "none")]
        )
    assert stop.value.code == 1
    assert "error: InvalidIndex: no index" in capsys.readouterr().err


def test_search_defaults_to_hybrid_with_reranking_and_can_be_turned_off() -> None:
    args, _ = cli._parse(["retrieve"])
    assert (args.search, args.rerank) == ("hybrid", True)
    args, _ = cli._parse(["retrieve", "--search", "dense", "--no-rerank"])
    assert (args.search, args.rerank) == ("dense", False)
    assert CANDIDATES == 20


def test_an_index_of_the_fake_embedder_is_reranked_without_a_model() -> None:
    args, _ = cli._parse(["retrieve"])
    chunk = Chunk(doc_id="Lei nº 1", text="texto", articles=[])
    index = Index("fake", [chunk], np.zeros((1, 1)))
    assert isinstance(cli._reranker(args, index), FakeReranker)


def test_download_of_v2_reads_its_own_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Path, Path]] = []
    monkeypatch.setattr(cli, "download", lambda m, t, optional: seen.append((m, t)) or [])
    cli.main(["download"])
    cli.main(["download", "--dataset", "v2"])
    assert seen == [
        (Path("configs/data.json"), Path("data/raw")),
        (Path("configs/data_v2.json"), Path("data/v2")),
    ]


def test_v2_from_index_to_the_budget_report(
    v2_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["001"], "test": ["002"]}))
    where = ["--dataset", "v2", "--data", str(v2_dir), "--split-file", str(split)]
    index, rows = str(tmp_path / "index"), tmp_path / "rows.jsonl"
    cli.main(["index", *where, "--index", index, "--embedder", "fake", "--chunking", "multi"])
    stored = json.loads((tmp_path / "index" / "chunks.json").read_text())["chunks"]
    assert all(chunk["tokens"] == len(chunk["text"].split()) for chunk in stored)
    assert any(chunk["text"].startswith("Lei nº 9.250 | ") for chunk in stored)

    cli.main(["retrieve", *where, "--index", index, "--out", str(rows), "--depth", "50"])
    report = tmp_path / "report.json"
    cli.main(["evaluate", str(rows), *where, "--out", str(report), "--budget", "10000"])
    found = json.loads(report.read_text())
    assert found["token_budget"] == 10000
    assert found["metrics"]["article_recall_budget"] == {"mean": 1.0, "n": 1}
    cli.main(["evaluate", str(rows), *where, "--out", str(report)])
    without = json.loads(report.read_text())
    assert "token_budget" not in without and "article_recall_budget" not in without["metrics"]

    capsys.readouterr()
    cli.main(["context-tokens", str(rows)])
    assert "first 5 chunks, median of the sum per question:" in capsys.readouterr().out


def test_a_budget_needs_predictions_with_token_counts(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    where = run_index(data_dir, tmp_path)
    rows = tmp_path / "rows.jsonl"
    cli.main(["retrieve", *where, "--out", str(rows)])
    assert "tokens" not in rows.read_text().replace("input_tokens", "").replace(
        "output_tokens", ""
    ).replace("reasoning_tokens", "")
    for command in (["evaluate", str(rows), *where[:4], "--budget", "100"],):
        with pytest.raises(SystemExit) as stop:
            cli.main([*command, "--out", str(tmp_path / "report.json")])
        assert stop.value.code == 1
    assert "no token counts" in capsys.readouterr().err


@pytest.mark.parametrize("chunking", ["fixed-header", "one-article", "multi"])
def test_the_new_arms_need_the_structure_that_only_v2_has(data_dir: Path, chunking: str) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(["index", "--data", str(data_dir), "--chunking", chunking])
    assert stop.value.code == 2


def test_each_dataset_has_its_own_default_files() -> None:
    args, _ = cli._parse(["retrieve", "--dataset", "v2"])
    assert (args.data, args.index) == (Path("data/v2"), Path("data/index-v2"))
    args, _ = cli._parse(["retrieve"])
    assert (args.data, args.index) == (Path("data/raw"), Path("data/index"))
    assert (args.depth, args.candidates) == (0, CANDIDATES)
