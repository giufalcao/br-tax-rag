"""One identity for each law and article, whatever the spelling."""

import re
import unicodedata
from collections.abc import Iterable, Mapping

_ARTICLE = re.compile(r"(\d{1,4}(?:\.\d{3})?)\s*(?:\.?\s*[ºo°])?(-[A-Za-z]\b)?")
_RANGE = re.compile(rf"{_ARTICLE.pattern}\s+(?:a|ao)\s+{_ARTICLE.pattern}")
_NUMBER = re.compile(r"(\d[\d.]*)")
_MARKER = re.compile(r"\bn\s?\.?\s?[o°]?\.?\s*(?=\d)")
# The year of issue, read after the number: "26/08/2020", "/95", "de 3 de maio de 1985", "701 2016".
_YEARS = (
    re.compile(r"\b\d{1,2}[/.]\d{1,2}[/.]((?:19|20)\d\d)\b"),
    re.compile(
        r"(?:/|\bde |\bde \d{1,2}o? de [a-z]+ de |^ )((?:19|20)\d\d|(?<=/)\d\d|(?<=de )\d\d)"
        r"(?![\d.]| de )"
    ),
)
# The income tax regulation is usually named without the number of the decree that carries it.
_RIR = re.compile(r"\brir\b|regulamento do imposto (?:sobre a|de) renda")
_RIR_DECREES = {"2018": "9580", "1999": "3000", "99": "3000"}


def article_ids(raw: str) -> list[str]:
    """Article numbers named by a gold or predicted string; other labels yield none."""
    text = re.sub(r"^\s*art(?:igo)?s?\.?\s*", "", raw.strip(), flags=re.IGNORECASE)
    ids: list[str] = []
    for part in re.split(r",|\s+e\s+", text):
        span = _RANGE.fullmatch(part.strip())
        single = _ARTICLE.fullmatch(part.strip())
        if span:
            start, end = (int(span[i].replace(".", "")) for i in (1, 3))
            ids.extend(str(n) for n in range(start, end + 1))
        elif single:
            ids.append(single[1].replace(".", "") + (single[2] or "").upper())
        else:
            break  # what follows describes parts of the article, not other articles
    return ids


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("º", "o"))
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(ascii_text.replace("–", "-").replace("—", "-").split())


def _parse(name: str) -> tuple[tuple[str, str] | None, str | None]:
    """((kind, number), year), e.g. (("lei", "9250"), "1995"). Either part may be None."""
    text = re.sub(r"\([a-z]+\)", " ", _plain(name))  # an acronym such as (CLT) or (AD)
    text = re.sub(r"^in\b", "instrucao normativa", text)
    text = re.sub(r"^mp\b", "medida provisoria", text)
    text = re.sub(r"\bpgfn(?:[ /]?(?:crj|cat|pga)\b)*/?", "pgfn ", text)
    marked = _MARKER.search(text)
    number = _NUMBER.search(text, marked.end() if marked else 0)
    if not marked and _RIR.search(text):
        edition = re.search(r"\b(2018|1999|99)\b", text)
        return (("decreto", _RIR_DECREES[edition[1]]), None) if edition else (None, None)
    if not number:
        return None, None
    head = text[: marked.start() if marked else number.start()]
    head = head.split(",")[-1] if "," in head else head
    head = re.sub(r"^.*\baprovad[oa] pel[oa]\b", " ", head)
    head = re.sub(r"\b(rfb|srf|cosit|cst)\b", " ", head)
    key = re.sub(r"[^a-z]", "", head), number[1].rstrip(".").replace(".", "")
    year = None
    for pattern in _YEARS:
        found = pattern.search(text[number.end() :])
        if found:
            year = found[1]
            if len(year) == 2:
                year = ("19" if int(year) > 30 else "20") + year
            break
    return key, year


class LawResolver:
    """Map a free-text mention to a document id of the corpus.

    aliases maps duplicated documents to the id that is kept; titles maps the other names
    the dataset uses for a document to its id.
    """

    def __init__(
        self,
        doc_ids: Iterable[str],
        aliases: Mapping[str, str] | None = None,
        titles: Mapping[str, str] | None = None,
    ) -> None:
        names = {doc_id: doc_id for doc_id in doc_ids}
        for extra in (aliases or {}, titles or {}):
            for name, doc_id in extra.items():
                names.setdefault(name, doc_id)
        self._exact: dict[str, str] = {}
        self._keys: dict[tuple[str, str], set[str]] = {}
        self._years: dict[str, set[str]] = {}  # every year any name of a document carries
        for name, doc_id in names.items():
            self._exact.setdefault(_plain(name), doc_id)
            key, year = _parse(name)
            if key:
                self._keys.setdefault(key, set()).add(doc_id)
            if year:
                self._years.setdefault(doc_id, set()).add(year)

    def resolve(self, mention: str) -> str | None:
        exact = self._exact.get(_plain(mention))
        if exact:
            return exact
        key, year = _parse(mention)
        candidates = self._keys.get(key, set()) if key else set()
        if len(candidates) == 1:
            doc_id = next(iter(candidates))
            known = self._years.get(doc_id)
            return None if year and known and year not in known else doc_id
        matches = [d for d in candidates if year in self._years.get(d, ())]
        return matches[0] if len(matches) == 1 else None
