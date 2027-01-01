"""Cut documents into chunks: by size for v1, and in the ways under comparison for v2."""

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field

from br_tax_rag.articles import find_headings, label

SIZE = 2000
OVERLAP = 200
# The ways of cutting v2. "article" packs whole articles that fit; "one-article" never does.
CHUNKINGS = ("fixed", "fixed-header", "article", "one-article", "multi")
# Text between two articles this short (a chapter title) goes with the article next to it.
_SHORT_GAP = 200
_CAPUT_IN_HEADER = 500  # characters; 95% of the captions are shorter


# The Receita's own questions and answers are where the gold answers come from.
_ANSWER_SOURCE = re.compile(r"pergunt[aã]o|perguntas\W*e\W*respostas", re.IGNORECASE)


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    text: str
    articles: list[str]
    # Saved only when set, so that an index of v1 stays as it was.
    head: int = Field(
        default=0, exclude_if=lambda v: v == 0
    )  # length of the header before the body
    start: int | None = Field(
        default=None, exclude_if=lambda v: v is None
    )  # of the body, in the text
    tokens: int | None = Field(default=None, exclude_if=lambda v: v is None)  # header included


class Article(BaseModel):
    """Where an article is in the text of its document, as the structure of the law says."""

    model_config = ConfigDict(frozen=True)

    start: int
    end: int
    number: str
    chapter: str = ""
    caput: str = ""
    units: tuple[tuple[int, int], ...] = ()  # (start, end) of each paragraph and inciso


def headings(articles: list[Article]) -> list[tuple[int, str | None]]:
    """The positions in the form articles.label reads: None where an article ends."""
    following = [*(a.start for a in articles[1:]), None]
    found: list[tuple[int, str | None]] = []
    for article, start in zip(articles, following, strict=False):
        found.append((article.start, article.number))
        if start is None or start > article.end:
            found.append((article.end, None))
    return found


def split_text(text: str) -> list[tuple[int, int]]:
    """(start, end) of each chunk. It ends after a space when there is one in its second half."""
    if not text.strip():
        return []
    spans = []
    start = 0
    while len(text) - start > SIZE:
        space = text.rfind(" ", start + SIZE // 2, start + SIZE)
        end = space + 1 if space >= 0 else start + SIZE
        spans.append((start, end))
        start = end - OVERLAP
    return [*spans, (start, len(text))]


def split_by_article(text: str, starts: list[int]) -> list[tuple[int, int]]:
    """Cut at the articles: whole ones share a chunk while they fit; a longer one is cut alone."""
    edges = sorted({0, *starts, len(text)})
    spans: list[tuple[int, int]] = []
    open_at: int | None = None  # where the chunk being filled starts
    for start, end in zip(edges, edges[1:], strict=False):
        if open_at is not None and end - open_at > SIZE:
            spans.append((open_at, start))
            open_at = None
        if end - start > SIZE:
            spans += [(start + a, start + b) for a, b in split_text(text[start:end])]
        elif open_at is None:
            open_at = start
    if open_at is not None:
        spans.append((open_at, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def build_chunks(documents: dict[str, str], by_article: bool = False) -> list[Chunk]:
    chunks = []
    for doc_id, text in sorted(documents.items()):
        if _ANSWER_SOURCE.search(doc_id):
            continue
        headings = find_headings(text)
        chunks += [
            Chunk(doc_id=doc_id, text=text[start:end], articles=label(headings, start, end))
            for start, end in (
                split_by_article(text, [position for position, _ in headings])
                if by_article
                else split_text(text)
            )
        ]
    return chunks


def _chunk(doc_id: str, text: str, start: int, articles: list[str], header: str = "") -> Chunk:
    header = f"{header}\n" if header else ""
    return Chunk(
        doc_id=doc_id, text=header + text, articles=articles, head=len(header), start=start
    )


def _address(doc_id: str, chapter: str, numbers: list[str]) -> str:
    named = f"art. {', '.join(numbers)}" if numbers else ""
    return " | ".join(part for part in (doc_id, chapter, named) if part)


def _windows(doc_id: str, text: str, articles: list[Article], chunking: str) -> list[Chunk]:
    """Arm 0 and arm 1, and "article": pieces of about SIZE characters."""
    found = headings(articles)
    spans = (
        split_by_article(text, [a.start for a in articles])
        if chunking == "article"
        else split_text(text)
    )
    chunks = []
    for start, end in spans:
        numbers = label(found, start, end)
        header = ""
        if chunking == "fixed-header":
            chapter = next((a.chapter for a in articles if a.end > start and a.start < end), "")
            header = _address(doc_id, chapter, numbers)
        chunks.append(_chunk(doc_id, text[start:end], start, numbers, header))
    return chunks


def _segments(text: str, articles: list[Article]) -> list[tuple[int, int, Article | None]]:
    """The whole text, cut at the articles. A short stretch between two goes with one of them."""
    segments: list[tuple[int, int, Article | None]] = []
    done = 0
    for article in articles:
        start = article.start
        if len(text[done:start].strip()) > _SHORT_GAP:
            segments.append((done, start, None))
        else:
            start = done
        segments.append((start, article.end, article))
        done = article.end
    if len(text[done:].strip()) > _SHORT_GAP:
        segments.append((done, len(text), None))
    else:
        start, _, last = segments.pop()
        segments.append((start, len(text), last))
    return segments


def _strip_start(text: str, start: int, end: int) -> int:
    return end - len(text[start:end].lstrip())


def _under_caput(doc_id: str, article: Article, with_caput: bool) -> str:
    header = _address(doc_id, article.chapter, [article.number])
    caput = " ".join(article.caput.split())
    if len(caput) > _CAPUT_IN_HEADER:
        caput = caput[:_CAPUT_IN_HEADER] + "…"
    return f"{header}\n{caput}" if with_caput and caput else header


def _by_article(doc_id: str, text: str, articles: list[Article]) -> list[Chunk]:
    """Arm 2: one article per chunk; a long one is cut at its paragraphs and incisos."""
    chunks = []
    for first, end, article in _segments(text, articles):
        first = _strip_start(text, first, end)
        body = text[first:end]
        units = [a - first for a, _ in article.units] if article else []
        spans = split_by_article(body, units) if len(body) > SIZE else [(0, len(body))]
        for a, b in spans:
            header = doc_id
            if article:
                # A piece that begins after the article does not carry its caput.
                header = _under_caput(doc_id, article, first + a > article.start)
            numbers = [article.number] if article else []
            chunks.append(_chunk(doc_id, body[a:b], first + a, numbers, header))
    return chunks


def _units(doc_id: str, text: str, articles: list[Article]) -> list[Chunk]:
    """Arm 3 adds each paragraph and inciso on its own, under the address and the caput."""
    return [
        _chunk(
            doc_id,
            text[start + a : start + b],
            start + a,
            [article.number],
            _under_caput(doc_id, article, True),
        )
        for article in articles
        for start, end in article.units
        for a, b in split_text(text[start:end])
    ]


def build_located_chunks(
    documents: dict[str, str], articles: dict[str, list[Article]], chunking: str
) -> list[Chunk]:
    """The chunks of v2, where the structure of each law says where its articles are."""
    chunks = []
    for doc_id, text in sorted(documents.items()):
        if _ANSWER_SOURCE.search(doc_id):
            continue
        found = articles[doc_id]
        if chunking in ("one-article", "multi") and found:
            chunks += _by_article(doc_id, text, found)
            if chunking == "multi":
                chunks += _units(doc_id, text, found)
        elif chunking in ("one-article", "multi"):
            chunks += [_chunk(doc_id, text[a:b], a, [], doc_id) for a, b in split_text(text)]
        else:
            chunks += _windows(doc_id, text, found, chunking)
    return chunks


def _normalised(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def leaks(answers: dict[str, str], chunks: list[Chunk]) -> list[tuple[str, str]]:
    """(question, document) for each chunk that holds a whole gold answer."""
    texts = [(chunk.doc_id, _normalised(chunk.text)) for chunk in chunks]
    found = {
        (question_id, doc_id)
        for question_id, answer in answers.items()
        if (wanted := _normalised(answer))
        for doc_id, text in texts
        if wanted in text
    }
    return sorted(found)
