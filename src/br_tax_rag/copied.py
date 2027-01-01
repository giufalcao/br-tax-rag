"""How much of each gold answer is copied from the corpus. Deterministic: no model, no network."""

import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from br_tax_rag.data import DataFormatError, Dataset, read_json

LABEL_VERSION = 1  # raise it when a rule below changes
RUN = 13  # words in a row, equal to the corpus, that count as copied
HALF = 0.5
LABELS = ("clean", "law", "source", "leak", "unreviewed")
LEAKED = ("leak", "unreviewed")

_LAWS = re.compile(r"(Lei|Decreto|Medida|Constitu|Código|Emenda|Instrução|IN |Convenção|Resolução)")
# The manual of questions and answers, as a ruling names it when it quotes it.
_QUOTES = re.compile(
    r"perguntas\s+e\s+respostas.{0,80}?(irpf|imposto|exerc|pessoa f[ií]sica)"
    r"|pergunt[aã]o"
    r"|(irpf|imposto[^.]{0,40}).{0,40}perguntas\s+e\s+respostas"
    r"|pergunta\s+(n[ºo.]\s*)?\d{1,3}\s+d[oe]\s+[\"“‘']?perguntas",
    re.IGNORECASE | re.DOTALL,
)


class _Verdict(BaseModel):
    verdict: Literal["source", "leak", "unsure"]


class _Review(BaseModel):
    overlap_words: int
    questions: dict[str, _Verdict]


def load_review(path: Path) -> dict[str, str]:
    """The verdict of each doubtful copy that somebody read."""
    review = read_json(path, _Review)
    if review.overlap_words != RUN:
        raise DataFormatError(f"{path.name}: overlap_words is not {RUN}")
    return {question: row.verdict for question, row in review.questions.items()}


def quoting_documents(documents: dict[str, str]) -> set[str]:
    return {doc_id for doc_id, text in documents.items() if _QUOTES.search(text)}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())


def _runs(words: list[str]) -> Iterator[tuple[str, ...]]:
    return zip(*(words[i:] for i in range(RUN)), strict=False)


def _share(words: list[str], found: set[tuple[str, ...]]) -> float:
    covered: set[int] = set()
    for start, run in enumerate(_runs(words)):
        if run in found:
            covered.update(range(start, start + RUN))
    return len(covered) / len(words) if words else 0.0


def shares(answers: dict[str, str], documents: dict[str, str]) -> dict[str, tuple[float, float]]:
    """(copied from any document, copied from laws) as shares of the words of each answer."""
    words = {question: _words(answer) for question, answer in answers.items()}
    wanted = {run for answer in words.values() for run in _runs(answer)}
    found: set[tuple[str, ...]] = set()
    in_laws: set[tuple[str, ...]] = set()
    # The answers are few and the corpus is large: look for their runs in each document.
    for doc_id, text in documents.items():
        here = wanted.intersection(_runs(_words(text)))
        found |= here
        if _LAWS.match(doc_id):
            in_laws |= here
    return {q: (_share(w, found), _share(w, in_laws)) for q, w in words.items()}


def _label(copied: float, law: float, verdict: str | None, threshold: float) -> str:
    if copied < threshold:
        return "clean"
    # Under half, which only a lower threshold reaches: law is most of what was copied.
    if law >= HALF or (copied < HALF and 2 * law >= copied):
        return "law"
    if verdict == "source":
        return "source"
    # The verdicts were given to answers at least half copied.
    return "leak" if verdict and copied >= HALF else "unreviewed"


def label_answers(
    dataset: Dataset, review: dict[str, str], threshold: float = HALF
) -> dict[str, str]:
    found = shares({q.id: q.answer for q in dataset.questions}, dataset.documents)
    return {
        question: _label(copied, law, review.get(question), threshold)
        for question, (copied, law) in found.items()
    }
