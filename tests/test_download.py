import hashlib
import json
from pathlib import Path

import pytest

from br_tax_rag.data import DataFormatError
from br_tax_rag.download import HashMismatch, download


def manifest(tmp_path: Path, content: bytes, sha: str | None = None) -> Path:
    source = tmp_path / "remote"
    source.mkdir(exist_ok=True)
    (source / "a.json").write_bytes(content)
    path = tmp_path / "data.json"
    digest = sha or hashlib.sha256(content).hexdigest()
    path.write_text(json.dumps({"base_url": source.as_uri(), "files": {"a.json": digest}}))
    return path


def test_downloads_and_verifies(tmp_path: Path) -> None:
    fetched = download(manifest(tmp_path, b"[1]"), tmp_path / "raw")
    assert fetched == ["a.json"]
    assert (tmp_path / "raw" / "a.json").read_bytes() == b"[1]"


def test_second_run_fetches_nothing(tmp_path: Path) -> None:
    config = manifest(tmp_path, b"[1]")
    download(config, tmp_path / "raw")
    assert download(config, tmp_path / "raw") == []


def test_wrong_hash_is_rejected_and_leaves_no_file(tmp_path: Path) -> None:
    with pytest.raises(HashMismatch):
        download(manifest(tmp_path, b"[1]", sha="0" * 64), tmp_path / "raw")
    assert not (tmp_path / "raw" / "a.json").exists()


def test_optional_files_only_when_asked(tmp_path: Path) -> None:
    config = manifest(tmp_path, b"[1]")
    content = json.loads(config.read_text())
    (tmp_path / "remote" / "big.json").write_bytes(b"[2]")
    content["optional"] = {"big.json": hashlib.sha256(b"[2]").hexdigest()}
    config.write_text(json.dumps(content))
    assert download(config, tmp_path / "raw") == ["a.json"]
    assert download(config, tmp_path / "raw", include_optional=True) == ["big.json"]


@pytest.mark.parametrize("content", ["not json", "[]", '{"base_url": "file:///x"}'])
def test_malformed_manifest_is_a_format_error(tmp_path: Path, content: str) -> None:
    config = tmp_path / "data.json"
    config.write_text(content)
    with pytest.raises(DataFormatError, match="data.json"):
        download(config, tmp_path / "raw")


def test_files_in_folders_and_with_accents(tmp_path: Path) -> None:
    (tmp_path / "remote" / "lexml").mkdir(parents=True)
    (tmp_path / "remote" / "lexml" / "declaração.xml").write_bytes(b"<a/>")
    config = tmp_path / "data.json"
    files = {"lexml/declaração.xml": hashlib.sha256(b"<a/>").hexdigest()}
    config.write_text(json.dumps({"base_url": (tmp_path / "remote").as_uri(), "files": files}))

    assert download(config, tmp_path / "raw") == ["lexml/declaração.xml"]
    assert (tmp_path / "raw" / "lexml" / "declaração.xml").read_bytes() == b"<a/>"
    assert download(config, tmp_path / "raw") == []


def test_the_v2_dataset_is_pinned_to_one_commit() -> None:
    manifest = json.loads(Path("configs/data_v2.json").read_text())
    assert "9087e2980ec339139ff51b43e88952178d1ef548" in manifest["base_url"]
    names = manifest["files"]
    assert {"dataset/documents.jsonl", "dataset/questions.jsonl"} <= set(names)
    assert sum(name.endswith(".xml") for name in names) == 633
