"""Money, percentages, dates and durations, written in one canonical form."""

import re

_MONTHS = (
    "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro"
).split()
# Thousands with "." first; otherwise "," or "." is the decimal mark.
_THOUSANDS = r"\d{1,3}(?:\.\d{3})+(?!\d)(?:,\d+)?"
_NUMBER = rf"{_THOUSANDS}|\d+(?:[.,]\d+)?"
_DATE = r"(?:\d{1,2}º?\s+de\s+\w+\s+de\s+\d{4}|\d{1,2}[/.]\d{1,2}[/.]\d{4})"
# A law's own date is part of its name, not a value of the answer.
_ORDINAL = r"n[º°o.]*s?"  # nº, n., nºs
_LAW_NUMBER = r"\d[\d./]*(?:-\s?\d+)?"  # 9.250, 2.158-35
# "nº X, de <date>" names a norm of any type, also with several numbers before one date.
_DATED = rf"{_LAW_NUMBER}(?:\s*(?:,|\be\b)\s*(?:{_ORDINAL}\s*)?{_LAW_NUMBER})*,?\s*de\s+{_DATE}"
# Without "nº" the type of the norm is what tells a number from any other.
_UNMARKED_NORM = (
    r"\b(?:lei|decreto|instru(?:ção|ções)\s+normativas?|medidas?\s+provisórias?|portaria|parecer|ato"
    r"|solução|resolução|emenda\s+constitucional|nota\b(?!\s+fiscal)|circular\b"
    r"|(?-i:IN|MP|ADI)\b)"  # acronyms only in capitals
    r"[^,;.%$\d]{0,60}?"  # the gap up to the number holds no value
    # Only a number that is not a year and is followed by a date is surely a norm.
    rf"\b(?!(?:19|20)\d\d\b)\d[\d.]*,?\s*de\s+{_DATE}"
)
_LAW = re.compile(
    rf"(?:\b{_ORDINAL}\s*{_DATED}|{_UNMARKED_NORM})"
    # Further norms of a list: ", nº 2, de <date>" or "e 3, de <date>".
    rf"(?:\s*(?:,\s*(?:e\s+)?|\be\s+)(?:{_ORDINAL}\s*)?{_DATED})*",
    re.IGNORECASE,
)
# Numbered and dated, but not a norm: the date after these is a value.
_NON_NORMS = (
    r"recibos?|processos?|parcelas?|notas?\s+fiscais?|nota\s+fiscal|contratos?|cheques?|boletos?"
    r"|faturas?|protocolos?|guias?|darfs?|apólices?|matrículas?|escrituras?|autos?\s+de\s+infração"
)
# Up to two qualifying words ("contrato de locação nº 7"), none of them the name of a norm.
_QUALIFIER = r"(?:\s+(?!(?:lei|decreto|portaria|resolução|instrução)\b)\w+){0,2}"
_NOT_A_NORM = re.compile(rf"\b(?:{_NON_NORMS}){_QUALIFIER}\s*$", re.IGNORECASE)
_MONEY = re.compile(
    rf"R\$\s*({_NUMBER})(?:\s+(milhão|milhões|bilhão|bilhões|mil)\b)?", re.IGNORECASE
)
_PERCENT = re.compile(rf"({_NUMBER})\s*%")
_NUMERIC_DATE = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")
_WRITTEN_DATE = re.compile(
    rf"\b(\d{{1,2}})º?\s+de\s+({'|'.join(_MONTHS)})\s+de\s+(\d{{4}})", re.IGNORECASE
)
_DURATION = re.compile(rf"\b({_NUMBER})\s*(?:\([^)]{{1,40}}\)\s*)?(dia|mês|mes|ano)", re.IGNORECASE)
_UNITS = {"mês": "month", "mes": "month", "dia": "day", "ano": "year"}
_SCALE = {
    "": 1,
    "mil": 1_000,
    "milhão": 1_000_000,
    "milhões": 1_000_000,
    "bilhão": 1_000_000_000,
    "bilhões": 1_000_000_000,
}


def _number(text: str) -> float:
    if re.fullmatch(_THOUSANDS, text):
        text = text.replace(".", "")
    return float(text.replace(",", "."))


def _drop_norm(match: re.Match[str]) -> str:
    # The noun sits before the number, also when the match begins at an earlier norm word.
    number = re.search(rf"\b{_ORDINAL}\s*\d", match.group(), re.IGNORECASE)
    end = match.start() + (number.start() if number else 0)
    before = match.string[max(0, end - 60) : end]
    return match.group() if _NOT_A_NORM.search(before) else " "


def extract_values(text: str) -> set[tuple[str, str]]:
    text = _LAW.sub(_drop_norm, text)
    found: set[tuple[str, str]] = set()
    for amount, scale in _MONEY.findall(text):
        found.add(("money", f"{_number(amount) * _SCALE[scale.lower()]:.2f}"))
    for amount in _PERCENT.findall(text):
        found.add(("percent", f"{_number(amount):g}"))
    for day, month, year in _NUMERIC_DATE.findall(text):
        found.add(("date", f"{year}-{int(month):02}-{int(day):02}"))
    for day, name, year in _WRITTEN_DATE.findall(text):
        found.add(("date", f"{year}-{_MONTHS.index(name.lower()) + 1:02}-{int(day):02}"))
    for amount, unit in _DURATION.findall(text):
        found.add((_UNITS[unit.lower()], f"{_number(amount):g}"))
    return found


def conflicts(values: set[tuple[str, str]], gold: set[tuple[str, str]]) -> bool:
    """A gold value is missing and another of its kind is there instead. Durations are one kind."""

    def kinds(items: set[tuple[str, str]]) -> set[str]:
        return {"duration" if kind in _UNITS.values() else kind for kind, _ in items}

    return bool(kinds(gold - values) & kinds(values - gold))
