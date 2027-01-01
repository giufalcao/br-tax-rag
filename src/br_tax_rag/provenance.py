"""How a predictions file was produced, written next to it. No clock: same run, same bytes."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from br_tax_rag.data import read_json


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def file_sha256(path: Path) -> str | None:
    return sha256(path.read_bytes()) if path.is_file() else None


def _git(*args: str) -> str | None:
    command = ["git", "-C", str(Path(__file__).parent), *args]
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # not a checkout, as in the image
        return None


def code_version() -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {"commit": _git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def _sidecar(predictions: Path) -> Path:
    return predictions.with_suffix(".provenance.json")


def write_sidecar(predictions: Path, produced: dict[str, Any]) -> None:
    text = json.dumps(produced, ensure_ascii=False, indent=2) + "\n"
    _sidecar(predictions).write_text(text, encoding="utf-8")


def read_sidecar(predictions: Path) -> dict[str, Any] | None:
    path = _sidecar(predictions)
    return read_json(path, dict[str, Any]) if path.exists() else None
