"""The v2.0 dataset (JSON lines and LexML files): the same Dataset, and where each article is."""

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Annotated
from xml.etree import ElementTree

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from br_tax_rag.chunking import Article
from br_tax_rag.data import DataFormatError, Dataset, Question
from br_tax_rag.normalize import law_number

logger = logging.getLogger("br_tax_rag")

_ARTICLE_ID = re.compile(r"art(\d+)u?(?:-(\d+))?")
_GROUPS = {"Parte", "Livro", "Titulo", "Subtitulo", "Capitulo", "Secao", "Subsecao"}
_UNITS = {"Paragrafo", "Inciso"}
# Elements inside a line of text. Every other one starts a line of its own.
_INLINE = {"span", "a", "b", "i", "u", "sup", "sub", "em", "strong", "Remissao", "NomePessoa"}


class _Document(BaseModel):
    document_id: str
    number: str | None
    title: str | None
    lexml_file: str
    lexml_annex_files: list[str]
    v1_files: list[str]


class _Reference(BaseModel):
    question_number: str
    document_id: str | None
    cited_title: str
    article_ids: list[str]


class _Question(BaseModel):
    question_number: str
    question_text: str
    answer_cleaned: str
    # A number, sometimes with a note: "560 (itens 3 e 4)".
    linked_questions: list[Annotated[str, Field(pattern=r"^\s*\d")]]


def _rows[T](path: Path, shape: type[T]) -> list[T]:
    adapter = TypeAdapter(shape)
    rows = []
    # Only "\n" ends a row: U+2028 and the like are legal inside a JSON string.
    for number, line in enumerate(path.read_bytes().split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            rows.append(adapter.validate_json(line))
        except ValidationError as error:
            first = error.errors()[0]
            place = ".".join(str(part) for part in first["loc"])
            raise DataFormatError(
                f"{path.name}: line {number}: {place or 'row'}: {first['msg']}"
            ) from error
    return rows


def _article_number(article_id: str) -> str | None:
    """LexML writes article N-A as artN-1. The result is written as normalize.article_ids does."""
    found = _ARTICLE_ID.fullmatch(article_id)
    if not found:
        return None
    suffix = f"-{chr(ord('A') + int(found[2]) - 1)}" if found[2] else ""
    return found[1] + suffix


class _NoDtd(ElementTree.TreeBuilder):
    """The files are downloaded: one with a document type, where entities live, is refused."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DataFormatError("a document type declaration is not accepted")


def _parse_xml(directory: Path, name: str) -> ElementTree.Element:
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise DataFormatError(f"{name}: outside {directory}")
    parser = ElementTree.XMLParser(target=_NoDtd())
    try:
        parser.feed(path.read_bytes())
        return parser.close()
    except (ElementTree.ParseError, DataFormatError) as error:
        raise DataFormatError(f"{path.name}: {error}") from error


def _tag(element: ElementTree.Element) -> str:
    return element.tag.rpartition("}")[2]


class _Writer:
    """The text of the XML with its layout spaces collapsed, keeping every position exact."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self.length = 0
        self._gap = ""
        self.articles: list[Article] = []
        self._caput = (-1, -1)  # of the latest article

    def text(self) -> str:
        return "".join(self._parts)

    def _next(self) -> int:
        """Where the next word will start."""
        return self.length + len(self._gap) if self.length else 0

    def _space(self, gap: str = " ") -> None:
        if gap == "\n" or not self._gap:
            self._gap = gap

    def _add(self, raw: str | None) -> None:
        if not raw:
            return
        if raw[0].isspace():
            self._space()
        if words := " ".join(raw.split()):
            piece = (self._gap if self.length else "") + words
            self._parts.append(piece)
            self.length += len(piece)
            self._gap = ""
        if raw[-1].isspace():
            self._space()

    def write(
        self,
        element: ElementTree.Element,
        chapter: tuple[str, ...] = (),
        units: list[tuple[int, int]] | None = None,
        quoted: bool = False,
    ) -> None:
        """units is the list of the article being written; quoted is inside another law's text."""
        tag = _tag(element)
        if tag == "Metadado":
            return
        if tag not in _INLINE:
            self._space("\n")
        start = self._next()
        if tag in _GROUPS:
            named = [c for c in element if _tag(c) in ("Rotulo", "NomeAgrupador")]
            label = " ".join(" ".join("".join(c.itertext()).split()) for c in named)
            chapter = (*chapter, label) if label else chapter
        number = None
        if tag == "Artigo" and not quoted:
            number = _article_number(element.get("id", ""))
            if number is None:
                logger.warning("article with an unknown id: %r", element.get("id"))
            else:
                units = []
        quoted = quoted or tag == "Alteracao"

        self._add(element.text)
        caput_end = None
        for child in element:
            if tag == "Caput" and caput_end is None and _tag(child) in ("Inciso", "Alteracao"):
                caput_end = self.length
            self.write(child, chapter, units, quoted)
            self._add(child.tail)
        if tag not in _INLINE:
            self._space("\n")
        if tag == "td":
            self._gap = " "

        if quoted or units is None:
            return
        if tag in _UNITS and self.length > start:
            units.append((start, self.length))
        elif tag == "Caput":
            self._caput = (start, self.length if caput_end is None else caput_end)
        elif number is not None:
            a, b = self._caput
            self.articles.append(
                Article(
                    start=start,
                    end=self.length,
                    number=number,
                    chapter=" > ".join(chapter),
                    caput=self.text()[a:b].strip() if a >= start else "",
                    units=tuple(sorted(units)),
                )
            )


def _read_law(directory: Path, document: _Document) -> tuple[str, list[Article]]:
    writer = _Writer()
    for name in (document.lexml_file, *document.lexml_annex_files):
        writer.write(_parse_xml(directory, name))
    return writer.text(), writer.articles


def _names(document: _Document, cited: Counter[str]) -> list[str]:
    """The id first, then the other v1 names that are the same document.

    The names of v1 with its number come first, shortest first, as v1 keeps them. Without one,
    the most cited title. A document without a number has nothing to contradict a v1 name.
    """
    base = document.number.split("-")[0].replace(".", "") if document.number else None
    v1 = [name.removesuffix(".txt") for name in document.v1_files]
    matching = [name for name in v1 if base is None or law_number(name) == base]
    if matching:
        return sorted(matching, key=lambda name: (len(name), name))
    titles = sorted(cited, key=lambda title: (-cited[title], len(title), title))
    return [(titles or [document.title or document.document_id])[0]]


def load_v2(directory: Path) -> tuple[Dataset, dict[str, list[Article]]]:
    """The dataset and, for each document, its articles in the order of its text."""
    rows = _rows(directory / "dataset" / "documents.jsonl", _Document)
    asked = _rows(directory / "dataset" / "questions.jsonl", _Question)
    references = _rows(directory / "dataset" / "references.jsonl", _Reference)
    known = {row.document_id for row in rows}
    cited: dict[str, Counter[str]] = {}
    for ref in references:
        if ref.document_id is None:
            continue
        if ref.document_id not in known:
            raise DataFormatError(f"references.jsonl: unknown document {ref.document_id}")
        cited.setdefault(ref.document_id, Counter())[ref.cited_title] += 1

    ids: dict[str, str] = {}  # document_id of v2 -> id here
    documents: dict[str, str] = {}
    aliases: dict[str, str] = {}
    articles: dict[str, list[Article]] = {}
    for row in rows:
        doc_id, *others = _names(row, cited.get(row.document_id, Counter()))
        if doc_id in documents:
            raise DataFormatError(f"documents.jsonl: two documents would be named {doc_id}")
        ids[row.document_id] = doc_id
        documents[doc_id], articles[doc_id] = _read_law(directory, row)
        aliases |= {other: doc_id for other in others}

    gold_docs: dict[str, set[str]] = {}
    gold_articles: dict[str, set[tuple[str, str]]] = {}
    titles: dict[str, set[str]] = {}
    for ref in references:
        if ref.document_id is None:
            continue
        doc_id = ids[ref.document_id]
        titles.setdefault(ref.cited_title, set()).add(doc_id)
        gold_docs.setdefault(ref.question_number, set()).add(doc_id)
        for article_id in ref.article_ids:
            number = _article_number(article_id)
            if number is None:
                raise DataFormatError(f"references.jsonl: unknown article id {article_id!r}")
            gold_articles.setdefault(ref.question_number, set()).add((doc_id, number))

    questions = [
        Question(
            id=raw.question_number,
            text=raw.question_text,
            answer=raw.answer_cleaned,
            gold_docs=gold_docs.get(raw.question_number, set()),
            gold_articles=gold_articles.get(raw.question_number, set()),
            links=tuple(re.findall(r"\d+", link)[0].zfill(3) for link in raw.linked_questions),
        )
        for raw in asked
    ]
    dataset = Dataset(
        questions=questions,
        documents=documents,
        aliases=aliases,
        titles={title: docs.pop() for title, docs in sorted(titles.items()) if len(docs) == 1},
    )
    return dataset, articles
