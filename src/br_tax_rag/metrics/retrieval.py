"""Ranked retrieval metrics over chunks.

A ranking is one collection of items (documents or articles) per retrieved chunk, in rank
order. The cut at k is the first k chunks. An empty chunk holds its position and scores nothing.
"""

import math
from collections.abc import Collection, Hashable, Sequence
from collections.abc import Set as AbstractSet


def _covered[T: Hashable](chunks: Sequence[Collection[T]], k: int) -> set[T]:
    return {item for chunk in chunks[:k] for item in chunk}


def recall_at_k[T: Hashable](
    chunks: Sequence[Collection[T]], gold: AbstractSet[T], k: int
) -> float:
    return len(_covered(chunks, k) & gold) / len(gold)


def hit_at_k[T: Hashable](chunks: Sequence[Collection[T]], gold: AbstractSet[T], k: int) -> float:
    return float(bool(_covered(chunks, k) & gold))


def precision_at_k[T: Hashable](
    chunks: Sequence[Collection[T]], gold: AbstractSet[T], k: int
) -> float:
    """Share of the first k chunks, or of all if there are fewer, with any gold item."""
    top = chunks[:k]
    return sum(any(item in gold for item in chunk) for chunk in top) / len(top) if top else 0.0


def reciprocal_rank[T: Hashable](chunks: Sequence[Collection[T]], gold: AbstractSet[T]) -> float:
    for position, chunk in enumerate(chunks, start=1):
        if any(item in gold for item in chunk):
            return 1 / position
    return 0.0


def ndcg_at_k[T: Hashable](chunks: Sequence[Collection[T]], gold: AbstractSet[T], k: int) -> float:
    """Binary nDCG: each gold item gains at the position of the first chunk that has it.

    A chunk is retrieved whole, so its items share its position and their order says nothing.
    """
    first: dict[T, int] = {}
    for position, chunk in enumerate(chunks[:k], start=1):
        for item in chunk:
            if item in gold:
                first.setdefault(item, position)
    found = sum(1 / math.log2(position + 1) for position in first.values())
    best = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    # Several gold items can share a high position and add up to more than the ideal.
    return min(1.0, found / best)
