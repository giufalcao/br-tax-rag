"""One identity for each law and article, whatever the spelling."""

import re
import unicodedata
from collections.abc import Iterable, Mapping

_ARTICLE = re.compile(r"(\d{1,4}(?:\.\d{3})?)\s*[ºo°]?(-[A-Z])?")
_RANGE = re.compile(rf"{_ARTICLE.pattern}\s+a\s+{_ARTICLE.pattern}")
_NUMBER = re.compile(r"\b(\d[\d.]*)")


def article_ids(raw: str) -> list[str]:
    """Article numbers named by a gold or predicted string; other labels yield none."""
    text = re.sub(r"^\s*art(?:igo)?s?\.?\s*", "", raw.strip(), flags=re.IGNORECASE)
    ids: list[str] = []
    for part in re.split(r"\s+e\s+", text.split(",")[0]):
        span = _RANGE.fullmatch(part.strip())
        single = _ARTICLE.fullmatch(part.strip())
        if span:
            start, end = (int(span[i].replace(".", "")) for i in (1, 3))
            ids.extend(str(n) for n in range(start, end + 1))
        elif single:
            ids.append(single[1].replace(".", "") + (single[2] or ""))
    return ids


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("º", "o"))
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(ascii_text.split())


def _key(name: str) -> tuple[str, str] | None:
    """(kind, number), e.g. ("lei", "9250"). None when the name carries no number."""
    text = re.sub(r"^in\b", "instrucao normativa", _plain(name))
    marked = re.search(r"\bn(?:o|o\.|\.|°)?\s*(?=\d)", text)
    number = _NUMBER.search(text, marked.end() if marked else 0)
    if not number:
        return None
    head = text[: marked.start() if marked else number.start()]
    head = head.split(",")[-1] if "," in head else head
    head = re.sub(r"\b(rfb|srf|cosit|cst)\b", " ", head)
    return re.sub(r"[^a-z]", "", head), number[1].rstrip(".").replace(".", "")


def _year(name: str) -> str | None:
    """Year of issue written after the number: "de 1995", "/95" or "de 3 de maio de 1985"."""
    text = _plain(name)
    found = re.search(r"(?:/|de |\s)((?:19|20)\d\d|\d\d)\s*(?:-.*)?$", text)
    if not found:
        return None
    year = found[1]
    return year if len(year) == 4 else ("19" if int(year) > 30 else "20") + year


class LawResolver:
    """Map a free-text mention to a document id of the corpus."""

    def __init__(self, doc_ids: Iterable[str], aliases: Mapping[str, str] | None = None) -> None:
        self._exact: dict[str, str] = {}
        self._keys: dict[tuple[str, str], set[str]] = {}
        aliases = aliases or {}
        for name in [*doc_ids, *aliases]:
            doc_id = aliases.get(name, name)
            self._exact[_plain(name)] = doc_id
            key = _key(name)
            if key:
                self._keys.setdefault(key, set()).add(doc_id)

    def resolve(self, mention: str) -> str | None:
        exact = self._exact.get(_plain(mention))
        if exact:
            return exact
        key = _key(mention)
        matches = self._keys.get(key, set()) if key else set()
        if len(matches) > 1:
            year = _year(mention)
            matches = {m for m in matches if year and _year(m) == year}
        return next(iter(matches)) if len(matches) == 1 else None
