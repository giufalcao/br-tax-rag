import json
from pathlib import Path

import pytest

from br_tax_rag import cli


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
