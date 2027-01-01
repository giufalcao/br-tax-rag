"""Fetch the dataset at a pinned revision and verify every file."""

import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

from pydantic import BaseModel

from br_tax_rag.data import read_json


class HashMismatch(ValueError):
    pass


class _Manifest(BaseModel):
    base_url: str
    files: dict[str, str]  # name -> sha256
    optional: dict[str, str] = {}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(manifest: Path, target: Path, include_optional: bool = False) -> list[str]:
    """Download the files that are missing or changed. Return their names."""
    config = read_json(manifest, _Manifest)
    files = config.files | (config.optional if include_optional else {})
    target.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name, expected in files.items():
        path = target / name
        if path.exists() and sha256(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.part")
        urllib.request.urlretrieve(f"{config.base_url}/{urllib.parse.quote(name)}", partial)
        if sha256(partial) != expected:
            partial.unlink()
            raise HashMismatch(name)
        partial.replace(path)
        fetched.append(name)
    return fetched
