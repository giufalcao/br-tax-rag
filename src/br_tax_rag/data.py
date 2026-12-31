"""The dataset as typed records."""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from br_tax_rag.normalize import article_ids

QUESTIONS = "questions_QA_2024_v1.1.json"
DOCUMENTS = "referred_legal_documents_QA_2024_v1.1.json"


class Question(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    theme: str
    text: str
    answer: str
    gold_docs: set[str]
    gold_articles: set[tuple[str, str]]
    links: tuple[str, ...]


class Dataset(BaseModel):
    model_config = ConfigDict(frozen=True)

    questions: list[Question]
    documents: dict[str, str]
    aliases: dict[str, str]


def _aliases(documents: dict[str, str]) -> dict[str, str]:
    """The corpus stores some laws twice. Map each copy to one id."""
    first: dict[str, str] = {}
    aliases = {}
    for doc_id in sorted(documents, key=lambda d: (len(d), d)):
        kept = first.setdefault(documents[doc_id].strip(), doc_id)
        if kept != doc_id:
            aliases[doc_id] = kept
    return aliases


def _question(raw: dict[str, Any], aliases: dict[str, str]) -> Question:
    refs = [r for group in raw["all_formatted_references"].values() for r in group]

    def canonical(ref: dict[str, Any]) -> str:
        doc_id = str(ref["file"]).removesuffix(".txt")
        return aliases.get(doc_id, doc_id)

    docs = {canonical(r) for r in refs}
    articles = {
        (canonical(r), number)
        for r in refs
        for article in r.get("artigos") or []
        for number in article_ids(article["artigo"])
    }
    return Question(
        id=raw["question_number"],
        theme=raw["question_summary"],
        text=raw["question_text"],
        answer="\n".join(raw["answer_cleaned"]),
        gold_docs=docs,
        gold_articles=articles,
        links=tuple(str(link).zfill(3) for link in raw["linked_questions"]),
    )


def load_dataset(directory: Path) -> Dataset:
    questions = json.loads((directory / QUESTIONS).read_text())
    documents = json.loads((directory / DOCUMENTS).read_text())
    texts = {d["filename"].removesuffix(".txt"): d["filedata"] for d in documents}
    aliases = _aliases(texts)
    return Dataset(
        questions=[_question(q, aliases) for q in questions],
        documents={k: v for k, v in texts.items() if k not in aliases},
        aliases=aliases,
    )
