"""Ranked retrieval metrics. Repeated items count once, at their first position."""

from collections.abc import Hashable, Sequence
from collections.abc import Set as AbstractSet


def recall_at_k[T: Hashable](ranked: Sequence[T], gold: AbstractSet[T], k: int) -> float:
    return len(set(list(dict.fromkeys(ranked))[:k]) & gold) / len(gold)


def reciprocal_rank[T: Hashable](ranked: Sequence[T], gold: AbstractSet[T]) -> float:
    for position, item in enumerate(dict.fromkeys(ranked), start=1):
        if item in gold:
            return 1 / position
    return 0.0
