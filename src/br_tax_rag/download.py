"""Fetch the dataset at a pinned revision and verify every file."""

import hashlib
import json
import urllib.request
from pathlib import Path


class HashMismatch(ValueError):
    pass


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(manifest: Path, target: Path, include_optional: bool = False) -> list[str]:
    """Download the files that are missing or changed. Return their names."""
    config = json.loads(manifest.read_text())
    files = config["files"] | (config.get("optional", {}) if include_optional else {})
    target.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name, expected in files.items():
        path = target / name
        if path.exists() and sha256(path) == expected:
            continue
        partial = target / f"{name}.part"
        urllib.request.urlretrieve(f"{config['base_url']}/{name}", partial)
        if sha256(partial) != expected:
            partial.unlink()
            raise HashMismatch(name)
        partial.replace(path)
        fetched.append(name)
    return fetched
