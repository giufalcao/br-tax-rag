"""Rule-based error taxonomy. The first failing stage is the primary cause."""

from dataclasses import dataclass

TAXONOMY_VERSION = 2


@dataclass(frozen=True)
class Signals:
    """What is known about one answer. The defaults mean nothing went wrong."""

    doc_retrieved: bool = True
    all_docs_retrieved: bool = True
    doc_in_context: bool = True
    article_in_context: bool = True
    empty: bool = False
    values_ok: bool = True
    conflicting_value: bool = False
    outside_corpus: bool = False
    invented: bool = False
    gold_cited: bool = True
    all_gold_cited: bool = True


def classify(signals: Signals) -> list[str]:
    """Categories in pipeline order: retrieval, generation, citation.

    A stage passes with any gold document, as in the funnel. So partial retrieval comes after
    every failed stage and is primary only when none failed.
    """
    some_docs_missed = signals.doc_retrieved and not signals.all_docs_retrieved
    partial = ["retrieval.doc_partial"] if some_docs_missed else []
    found = []
    if not signals.doc_retrieved:
        found.append("retrieval.doc_missed")
    elif not signals.doc_in_context:
        found.append("retrieval.cut_off")
    elif not signals.article_in_context:
        found.append("retrieval.article_missed")
    if signals.empty:
        return [*found, "generation.empty", *partial]
    if not signals.values_ok:
        kind = "wrong_value" if signals.conflicting_value else "missing_value"
        found.append(f"generation.{kind}")
    if signals.outside_corpus:
        found.append("citation.outside_corpus")
    if signals.invented:
        found.append("citation.invented")
    if signals.outside_corpus or signals.invented:
        return [*found, *partial]
    if not signals.gold_cited:
        found.append("citation.wrong")
    elif not signals.all_gold_cited:
        partial.append("citation.partial")
    return [*found, *partial]
