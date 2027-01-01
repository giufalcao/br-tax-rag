"""One identity for each law and article, whatever the spelling."""

import re
import unicodedata
from collections.abc import Iterable, Mapping

_ARTICLE = re.compile(r"(\d{1,4}(?:\.\d{3})?)\s*(?:\.?\s*[ºo°])?(-[A-Za-z]\b)?")
_RANGE = re.compile(rf"{_ARTICLE.pattern}\s+(?:a|ao)\s+{_ARTICLE.pattern}")
_NUMBER = re.compile(r"(\d[\d.]*)")
_MARKER = re.compile(r"\bn\s?\.?\s?[o°]?\.?\s*(?=\d)")
# The year of issue, only right after the number: "/95", " 2016", ", de 1995", ", de 26/12/95",
# ", de 3 de maio de 1985", ", de maio de 1985". Any later year belongs to something else.
_MONTH = "(?:jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez)[a-z]*"
_YEAR = re.compile(
    r"(?:-\d+)?"  # reissue of a provisional measure: 2.158-35
    rf"(?:/|\s*,?\s*(?:de )?(?:\d\d?[/.-]\d\d?[/.-]|(?:\d\d?o? de )?{_MONTH} de |(?=\d{{4}})))"
    r"((?:19|20)?\d\d)(?!\d)"
)
_SHORT_NAMES = (
    (re.compile(r"^in\b"), "instrucao normativa"),
    (re.compile(r"^mp\b"), "medida provisoria"),
    (re.compile(r"\bpgfn(?:[ /]?(?:crj|cat|pga)\b)*/?"), "pgfn "),
    # The income tax regulation is usually named without the number of its decree.
    *(
        (
            re.compile(
                r"^\D*(?:\brir|regulamento do imposto (?:sobre a|de) renda)"
                rf"\W*(?:de )?{edition}\b.*"
            ),
            decree,
        )
        for edition, decree in (("2018", "decreto 9580"), ("(?:19)?99", "decreto 3000"))
    ),
)
# What comes before the kind: "Regulamento ..., aprovado pelo Decreto", "Regulamento ... (Decreto".
_LEAD_IN = re.compile(r"[,(]|\baprovad[oa] pel[oa]\b")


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
    for pattern, name_in_full in _SHORT_NAMES:
        text = pattern.sub(name_in_full, text)
    marked = _MARKER.search(text)
    number = _NUMBER.search(text, marked.end() if marked else 0)
    if not number:
        return None, None
    head = _LEAD_IN.split(text[: marked.start() if marked else number.start()])[-1]
    head = re.sub(r"\b(rfb|srf|cosit|cst)\b", " ", head)
    key = re.sub(r"[^a-z]", "", head), number[1].rstrip(".").replace(".", "")
    found = _YEAR.match(text, number.end())
    if not found:
        return key, None
    year = found[1]
    return key, year if len(year) == 4 else ("19" if int(year) > 30 else "20") + year


def law_number(name: str) -> str | None:
    """The number a name gives its law, without dots: "Lei nº 9.250" -> "9250"."""
    key, _ = _parse(name)
    return key[1] if key else None


class LawResolver:
    """Map a free-text mention to a document id of the corpus.

    aliases maps duplicated documents to the id that is kept; titles maps the other names
    the dataset uses for a document to its id. A title may be wrong, so it never claims a
    (kind, number) that a corpus document already has.
    """

    def __init__(
        self,
        doc_ids: Iterable[str],
        aliases: Mapping[str, str] | None = None,
        titles: Mapping[str, str] | None = None,
    ) -> None:
        corpus = {doc_id: doc_id for doc_id in doc_ids} | dict(aliases or {})
        owned = {_parse(name)[0] for name in corpus}
        self._exact: dict[str, str] = {}
        self._keys: dict[tuple[str, str], set[str]] = {}
        self._years: dict[str, set[str]] = {}  # every year any name of a document carries
        for name, doc_id in [*corpus.items(), *(titles or {}).items()]:
            self._exact.setdefault(_plain(name), doc_id)
            key, year = _parse(name)
            if key and (name in corpus or key not in owned):
                self._keys.setdefault(key, set()).add(doc_id)
            if year:
                self._years.setdefault(doc_id, set()).add(year)

    def is_ambiguous(self, mention: str) -> bool:
        """Several documents carry this name and nothing in it tells them apart."""
        key, _ = _parse(mention)
        candidates = self._keys.get(key, set()) if key else set()
        return len(candidates) > 1 and self.resolve(mention) is None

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
