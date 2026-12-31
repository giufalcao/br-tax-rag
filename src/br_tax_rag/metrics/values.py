"""Money, percentages, dates and durations, written in one canonical form."""

import re

_MONTHS = (
    "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro"
).split()
_NUMBER = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?"
# A law's own date is part of its name, not a value of the answer.
_LAW = re.compile(
    r"\b(?:lei|decreto|instrução\s+normativa|medida\s+provisória|portaria|parecer|ato|solução"
    r"|resolução|emenda\s+constitucional)"
    r"[^,;.]{0,60}?n[º°o.]*\s*\d[\d./]*(?:,?\s*de\s+\d{1,2}º?\s+de\s+\w+\s+de\s+\d{4})?",
    re.IGNORECASE,
)
_MONEY = re.compile(rf"R\$\s*({_NUMBER})(?:\s+(mil|milhão|milhões))?", re.IGNORECASE)
_PERCENT = re.compile(rf"({_NUMBER})\s*%")
_NUMERIC_DATE = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")
_WRITTEN_DATE = re.compile(
    rf"\b(\d{{1,2}})º?\s+de\s+({'|'.join(_MONTHS)})\s+de\s+(\d{{4}})", re.IGNORECASE
)
_DURATION = re.compile(r"\b(\d+)\s*(?:\([^)]{1,40}\)\s*)?(dia|mês|mes|ano)", re.IGNORECASE)
_SCALE = {"": 1, "mil": 1_000, "milhão": 1_000_000, "milhões": 1_000_000}


def _number(text: str) -> float:
    return float(text.replace(".", "").replace(",", "."))


def extract_values(text: str) -> set[tuple[str, str]]:
    text = _LAW.sub(" ", text)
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
        unit = {"mês": "month", "mes": "month", "dia": "day", "ano": "year"}[unit.lower()]
        found.add((unit, str(int(amount))))
    return found
