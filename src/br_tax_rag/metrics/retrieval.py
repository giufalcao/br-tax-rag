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
    """Binary nDCG over the first k chunks, where a chunk takes one position per new gold item.

    The ideal holds every gold item, so 1.0 means that all of them came first.

    A chunk with no new gold item takes one position. A chunk is retrieved whole, so the order
    of its list says nothing and its other items do not count against it.
    """
    seen: set[T] = set()
    position = 1
    found = 0.0
    for chunk in chunks[:k]:
        new = {item for item in chunk if item in gold} - seen
        seen |= new
        found += sum(1 / math.log2(position + i + 1) for i in range(len(new)))
        position += max(1, len(new))
    return found / sum(1 / math.log2(i + 1) for i in range(1, len(gold) + 1))


def recall_within_budget[T: Hashable](
    chunks: Sequence[Collection[T]], tokens: Sequence[int], gold: AbstractSet[T], budget: int
) -> float:
    """Recall of the chunks read in rank order while their total tokens fit the budget."""
    used = fitting = 0
    for size in tokens:
        used += size
        if used > budget:
            break
        fitting += 1
    return recall_at_k(chunks, gold, fitting)
