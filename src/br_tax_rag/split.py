"""Seeded development and test split, stratified by having a gold reference."""

import random
from collections.abc import Iterable

from br_tax_rag.data import Question


def make_split(
    questions: list[Question], seed: int, test_share: float = 0.3
) -> dict[str, list[str]]:
    test: set[str] = set()
    for has_reference in (True, False):
        stratum = sorted(q.id for q in questions if bool(q.gold_docs) is has_reference)
        picked = random.Random(f"{seed}-{has_reference}").sample(
            stratum, round(len(stratum) * test_share)
        )
        test.update(picked)
    return {"dev": sorted({q.id for q in questions} - test), "test": sorted(test)}


def is_linked_to(
    questions: list[Question], ids: Iterable[str], others: Iterable[str]
) -> set[str]:
    """The ids that reference, or are referenced by, any of the others."""
    wanted, other = set(ids), set(others)
    linked: set[str] = set()
    for question in questions:
        for link in question.links:
            for a, b in ((question.id, link), (link, question.id)):
                if a in wanted and b in other:
                    linked.add(a)
    return linked
