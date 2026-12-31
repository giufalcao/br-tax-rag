"""The dataset as typed records."""

import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from br_tax_rag.normalize import article_ids

QUESTIONS = "questions_QA_2024_v1.1.json"
DOCUMENTS = "referred_legal_documents_QA_2024_v1.1.json"


class DataFormatError(ValueError):
    """A data file is not shaped as expected."""


def read_json[T](path: Path, shape: type[T]) -> T:
    """Only the content of the file can fail here; a bug in our own code stays a bug."""
    content = path.read_bytes()
    try:
        return TypeAdapter(shape).validate_json(content)
    except ValidationError as error:
        first = error.errors()[0]
        place = ".".join(str(part) for part in first["loc"])
        raise DataFormatError(f"{path.name}: {place or 'file'}: {first['msg']}") from error


class _RawArticle(BaseModel):
    artigo: str


class _RawReference(BaseModel):
    file: str
    título: str | None = None
    artigos: list[_RawArticle] | None = None


class _RawQuestion(BaseModel):
    question_number: str
    question_text: str
    answer_cleaned: list[str]
    all_formatted_references: dict[str, list[_RawReference]]
    # A number, sometimes with a note: "560 (itens 3 e 4)".
    linked_questions: list[Annotated[str, Field(pattern=r"^\s*\d", coerce_numbers_to_str=True)]]

    @property
    def references(self) -> list[_RawReference]:
        return [r for group in self.all_formatted_references.values() for r in group]


class _RawDocument(BaseModel):
    filename: str
    filedata: str


class _Split(BaseModel):
    dev: list[str]
    test: list[str]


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


def _doc_id(ref: _RawReference, aliases: dict[str, str]) -> str:
    doc_id = ref.file.removesuffix(".txt")
    return aliases.get(doc_id, doc_id)


def _titles(questions: list[_RawQuestion], aliases: dict[str, str]) -> dict[str, str]:
    """The names the references give each document. A title of two documents names none."""
    seen: dict[str, set[str]] = {}
    for raw in questions:
        for ref in raw.references:
            if ref.título:
                seen.setdefault(ref.título, set()).add(_doc_id(ref, aliases))
    return {title: docs.pop() for title, docs in sorted(seen.items()) if len(docs) == 1}


def _aliases(documents: dict[str, str]) -> dict[str, str]:
    """The corpus stores some laws twice. Map each copy to one id."""
    first: dict[str, str] = {}
    aliases = {}
    for doc_id in sorted(documents, key=lambda d: (len(d), d)):
        kept = first.setdefault(documents[doc_id].strip(), doc_id)
        if kept != doc_id:
            aliases[doc_id] = kept
    return aliases


def _question(raw: _RawQuestion, aliases: dict[str, str]) -> Question:
    articles = {
        (_doc_id(ref, aliases), number)
        for ref in raw.references
        for article in ref.artigos or []
        for number in article_ids(article.artigo)
    }
    return Question(
        id=raw.question_number,
        text=raw.question_text,
        answer="\n".join(raw.answer_cleaned),
        gold_docs={_doc_id(ref, aliases) for ref in raw.references},
        gold_articles=articles,
        links=tuple(re.findall(r"\d+", link)[0].zfill(3) for link in raw.linked_questions),
    )


def load_dataset(directory: Path) -> Dataset:
    documents = read_json(directory / DOCUMENTS, list[_RawDocument])
    texts = {d.filename.removesuffix(".txt"): d.filedata for d in documents}
    aliases = _aliases(texts)
    questions = read_json(directory / QUESTIONS, list[_RawQuestion])
    return Dataset(
        questions=[_question(q, aliases) for q in questions],
        documents={k: v for k, v in texts.items() if k not in aliases},
        aliases=aliases,
        titles=_titles(questions, aliases),
    )


def load_split(path: Path) -> dict[str, list[str]]:
    split = read_json(path, _Split)
    return {"dev": split.dev, "test": split.test}
