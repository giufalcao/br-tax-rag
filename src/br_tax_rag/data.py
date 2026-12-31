"""The dataset as typed records."""

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from br_tax_rag.normalize import article_ids

QUESTIONS = "questions_QA_2024_v1.1.json"
DOCUMENTS = "referred_legal_documents_QA_2024_v1.1.json"


class DataFormatError(ValueError):
    """A data file is not shaped as expected."""


@contextmanager
def _reading(path: Path) -> Iterator[None]:
    try:
        yield
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise DataFormatError(f"{path.name}: {type(error).__name__}: {error}") from error


class Question(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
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
    titles: dict[str, str] = {}


def _references(raw: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for group in raw["all_formatted_references"].values() for r in group]


def _doc_id(ref: dict[str, Any], aliases: dict[str, str]) -> str:
    doc_id = str(ref["file"]).removesuffix(".txt")
    return aliases.get(doc_id, doc_id)


def _titles(questions: list[dict[str, Any]], aliases: dict[str, str]) -> dict[str, str]:
    """The names the references give each document. A title of two documents names none."""
    seen: dict[str, set[str]] = {}
    for raw in questions:
        for ref in _references(raw):
            if ref.get("título"):
                seen.setdefault(ref["título"], set()).add(_doc_id(ref, aliases))
    return {title: docs.pop() for title, docs in sorted(seen.items()) if len(docs) == 1}


def _link(link: object) -> str:
    """A linked question number, without notes such as "560 (itens 3 e 4)"."""
    number = re.match(r"\s*(\d+)", str(link))
    if not number:
        raise ValueError(f"linked question without a number: {link!r}")
    return number[1].zfill(3)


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
    refs = _references(raw)
    docs = {_doc_id(r, aliases) for r in refs}
    articles = {
        (_doc_id(r, aliases), number)
        for r in refs
        for article in r.get("artigos") or []
        for number in article_ids(article["artigo"])
    }
    return Question(
        id=raw["question_number"],
        text=raw["question_text"],
        answer="\n".join(raw["answer_cleaned"]),
        gold_docs=docs,
        gold_articles=articles,
        links=tuple(_link(link) for link in raw["linked_questions"]),
    )


def load_dataset(directory: Path) -> Dataset:
    with _reading(directory / DOCUMENTS):
        documents = json.loads((directory / DOCUMENTS).read_text(encoding="utf-8"))
        texts = {d["filename"].removesuffix(".txt"): d["filedata"] for d in documents}
        aliases = _aliases(texts)
    with _reading(directory / QUESTIONS):
        questions = json.loads((directory / QUESTIONS).read_text(encoding="utf-8"))
        return Dataset(
            questions=[_question(q, aliases) for q in questions],
            documents={k: v for k, v in texts.items() if k not in aliases},
            aliases=aliases,
            titles=_titles(questions, aliases),
        )


def load_split(path: Path) -> dict[str, list[str]]:
    with _reading(path):
        content = json.loads(path.read_text(encoding="utf-8"))
        return {name: [str(i) for i in content[name]] for name in ("dev", "test")}
