"""Two reports on the same questions: is the difference more than chance?"""

import random
from typing import Any, NamedTuple

from br_tax_rag.copied import LEAKED

_RESAMPLES = 10_000


class Difference(NamedTuple):
    before: float
    after: float
    low: float  # 95% bootstrap interval of after - before, paired by question
    high: float
    better: int
    worse: int
    n: int


def compare(
    before: dict[str, Any], after: dict[str, Any], without_leak: bool = False
) -> dict[str, Difference]:
    first, second = (
        {row["id"]: row["metrics"] for row in report["per_question"]} for report in (before, after)
    )
    if before["split"] != after["split"] or first.keys() != second.keys():
        raise ValueError("the reports are not about the same questions")
    if without_leak:
        labels = {row["id"]: row.get("copy") for row in before["per_question"]}
        if None in labels.values():
            raise ValueError("the reports have no copy labels")
        first = {i: m for i, m in first.items() if labels[i] not in LEAKED}
    result = {}
    for name in sorted({name for metrics in first.values() for name in metrics}):
        pairs = [
            (first[i][name], second[i][name])
            for i in sorted(first)
            if name in first[i] and name in second[i]
        ]
        if not pairs:
            continue
        changes = [b - a for a, b in pairs]
        n = len(changes)
        draw = random.Random(0)
        means = sorted(sum(draw.choices(changes, k=n)) / n for _ in range(_RESAMPLES))
        result[name] = Difference(
            before=round(sum(a for a, _ in pairs) / n, 4),
            after=round(sum(b for _, b in pairs) / n, 4),
            low=round(means[int(0.025 * _RESAMPLES)], 4),
            high=round(means[int(0.975 * _RESAMPLES) - 1], 4),
            better=sum(c > 0 for c in changes),
            worse=sum(c < 0 for c in changes),
            n=n,
        )
    return result
