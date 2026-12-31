"""Rule-based error taxonomy. The first failing stage is the primary cause."""

from dataclasses import dataclass

TAXONOMY_VERSION = 1


@dataclass(frozen=True)
class Signals:
    """What is known about one answer. The defaults mean nothing went wrong."""

    doc_retrieved: bool = True
    doc_in_context: bool = True
    article_in_context: bool = True
    empty: bool = False
    values_ok: bool = True
    invented: bool = False
    gold_cited: bool = True


def classify(signals: Signals) -> list[str]:
    """Categories in pipeline order: retrieval, generation, citation."""
    found = []
    if not signals.doc_retrieved:
        found.append("retrieval.doc_missed")
    elif not signals.doc_in_context:
        found.append("retrieval.cut_off")
    elif not signals.article_in_context:
        found.append("retrieval.article_missed")
    if signals.empty:
        return [*found, "generation.empty"]
    if not signals.values_ok:
        found.append("generation.wrong_value")
    if signals.invented:
        found.append("citation.invented")
    elif not signals.gold_cited:
        found.append("citation.wrong")
    return found
