import json
from pathlib import Path
from typing import Any

import pytest


def question(
    number: str,
    refs: dict[str, list[dict[str, Any]]] | None = None,
    links: list[str] | None = None,
    answer: str = "Texto.",
) -> dict[str, Any]:
    return {
        "question_number": number,
        "question_summary": "TEMA",
        "question_text": f"Pergunta {number}?",
        "answer": [answer],
        "answer_cleaned": [answer],
        "all_formatted_references": refs or {},
        "linked_questions": links or [],
    }


def ref(file: str, *articles: str) -> dict[str, Any]:
    return {
        "título": file,
        "file": f"{file}.txt",
        "artigos": [{"artigo": a, "incisos": [], "parágrafos": []} for a in articles],
    }


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    questions = [
        question("001", {"Lei nº 9.250": [ref("Lei nº 9.250", "8º", "10 a 11")]}, ["002"]),
        question("002"),
    ]
    documents = [
        {"filename": "Lei nº 9.250.txt", "filedata": "Art. 8º Texto."},
        {"filename": "Lei nº 9.250, de 1995.txt", "filedata": "Art. 8º Texto."},
    ]
    (tmp_path / "questions_QA_2024_v1.1.json").write_text(json.dumps(questions))
    (tmp_path / "referred_legal_documents_QA_2024_v1.1.json").write_text(json.dumps(documents))
    return tmp_path
