"""Which articles of a law fall inside each piece of its text."""

import re

from br_tax_rag.normalize import article_ids

# A heading is written "Art." and a mention "art.": the capital is the first test.
_HEADING = re.compile(
    r"\b(?:ART|Art)(?:IGO|igo)?\b\s*\.?\s*"
    r"(?P<number>\d{1,4}(?:\.\d{3})?(?:\s*[ºo°](?![A-Za-z]))?(?:-[A-Z]\b)?)"
)
# What still makes it a mention: a word that leads to it ("no Art. 8º"), the law it belongs to
# right after it ("Art. 5º da Lei"), or an opening quote (the text of another law).
_LEADS_TO_IT = re.compile(
    r"(?:\b(?:[oa]s?|[nd][oa]s?|aos?|pel[oa]s?|[nd]este)\s+"
    r"|[\"“'‘(]"
    r"|(?<!\S)[\"“]\s+)$",  # a quote of its own, not the one that closes the text before
    re.IGNORECASE,
)
# A quoted line of dots stands for omitted text: the quote that ends it closes, it opens nothing.
_ENDS_ELIDED_LINE = re.compile(r"(?<!\S)[\"“]\.{3,}\s*[\"”]\s*\Z")
# A heading never goes on with a comma: that is a list of legal grounds ("Art. 97, inciso II").
_OF_ANOTHER = re.compile(
    r"\s*,|\.?\s*d[ao]\s+(?:Lei|Decreto|Medida Provisória|Instrução|Constituição|Código)\b",
    re.IGNORECASE,
)
# The whole text of another norm, quoted as a block: only its first words carry the quote mark.
_OPENS_QUOTE = re.compile(r":\s*[\"“]")
# The title of an annex. A lowercase word, a comma or a bracket before it make it a mention.
_ANNEX = re.compile(
    r"(?<![a-zà-ÿ,]\s)(?<![(\"“'])\b(?:ANEXO\b|Anexo (?:Único|[IVXL]+)\b)"
    r"(?!\s*,?\s*(?:desta|deste|a esta|à)\b)"
)


def find_headings(text: str) -> list[tuple[int, str | None]]:
    """(position, number) of each article of the document itself, in order.

    A number of None marks where an annex starts: no article goes on into it.
    """
    return _end_at_annexes(text, _drop_quoted_blocks(text, _headings(text)))


def _base(number: str) -> int:
    return int(number.split("-")[0])


def _drop_quoted_blocks(text: str, headings: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """After art. 1 opens a quote, what comes before art. 2 belongs to the quoted norm."""
    kept = []
    index = 0
    while index < len(headings):
        position, number = headings[index]
        kept.append((position, number))
        following = index + 1
        if following < len(headings):
            own = _base(number)
            jumps = _base(headings[following][1]) not in (own, own + 1)
            if jumps and _OPENS_QUOTE.search(text, position, headings[following][0]):
                back = (
                    i for i in range(following, len(headings)) if _base(headings[i][1]) == own + 1
                )
                following = next(back, following)
        index = following
    return kept


def _end_at_annexes(text: str, headings: list[tuple[int, str]]) -> list[tuple[int, str | None]]:
    """An annex has articles only if it numbers its own: from 1, or two in a row."""
    annexes = [
        match.start()
        for match in _ANNEX.finditer(text)
        if not _LEADS_TO_IT.search(text[max(0, match.start() - 12) : match.start()])
    ]
    found: list[tuple[int, str | None]] = []
    last = 0  # the latest article number; an annex before the first article ends nothing
    end = None  # where the annex we are in starts
    for index, (position, number) in enumerate(headings):
        while annexes and annexes[0] < position:
            start = annexes.pop(0)
            if last and end is None:
                end = start
        if end is not None:
            if _base(number) in (last, last + 1):
                end = None  # the numbering goes on: that was a mention
            elif _base(number) == 1 or (
                index + 1 < len(headings) and _base(headings[index + 1][1]) == _base(number) + 1
            ):
                found.append((end, None))
                end = None
            else:
                continue
        found.append((position, number))
        last = _base(number)
    if end is None and annexes and last:
        end = annexes[0]
    if end is not None:
        found.append((end, None))
    return found


def _headings(text: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for match in _HEADING.finditer(text):
        before = text[max(0, match.start() - 12) : match.start()]
        elided = _ENDS_ELIDED_LINE.search(text, max(0, match.start() - 600), match.start())
        if (_LEADS_TO_IT.search(before) and not elided) or _OF_ANOTHER.match(text, match.end()):
            continue
        found.extend((match.start(), number) for number in article_ids(match["number"]))
    return found


def label(headings: list[tuple[int, str | None]], start: int, end: int) -> list[str]:
    """The article in force at start and every article that begins before end."""
    before = [number for position, number in headings if position <= start]
    inside = [number for position, number in headings if start < position < end]
    return list(dict.fromkeys(n for n in [*before[-1:], *inside] if n))
