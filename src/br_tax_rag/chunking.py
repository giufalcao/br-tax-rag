"""Cut documents into chunks of fixed size. The texts have almost no line breaks."""

import re
import unicodedata

from pydantic import BaseModel, ConfigDict

from br_tax_rag.articles import find_headings, label

SIZE = 2000
OVERLAP = 200


# The Receita's own questions and answers are where the gold answers come from.
_ANSWER_SOURCE = re.compile(r"pergunt[aã]o|perguntas\W*e\W*respostas", re.IGNORECASE)


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    text: str
    articles: list[str]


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


def build_chunks(documents: dict[str, str]) -> list[Chunk]:
    chunks = []
    for doc_id, text in sorted(documents.items()):
        if _ANSWER_SOURCE.search(doc_id):
            continue
        headings = find_headings(text)
        chunks += [
            Chunk(doc_id=doc_id, text=text[start:end], articles=label(headings, start, end))
            for start, end in split_text(text)
        ]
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
