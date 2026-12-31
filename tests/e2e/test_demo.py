"""The demo that `docker compose run --rm demo` runs, on invented data."""

import subprocess
import sys
from pathlib import Path

DEMO = Path(__file__).parents[2] / "demo" / "run.py"


def test_demo_runs_the_command_end_to_end_and_shows_right_and_wrong_answers(
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [sys.executable, str(DEMO)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    for command in ("br-tax-rag download", "br-tax-rag split", "br-tax-rag evaluate"):
        assert f"$ {command}" in out
    for category in (
        "retrieval.doc_missed",
        "retrieval.article_missed",
        "retrieval.cut_off",
        "generation.wrong_value",
        "generation.empty",
        "citation.invented",
    ):
        assert f"| {category} |" in out
    assert "| doc_recall@5 |" in out and "| rouge_l |" in out
    # The base system, with the fake embedder and the fake model: no network, no key.
    for command in ("br-tax-rag index", "br-tax-rag estimate", "br-tax-rag answer"):
        assert f"$ {command}" in out
    assert "answers (rag, dev) written to" in out
    assert not list(tmp_path.iterdir())  # it works in its own temporary directory
