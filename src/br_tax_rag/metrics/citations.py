"""Set precision, recall and F1 of citations against the gold references."""

from collections.abc import Hashable
from collections.abc import Set as AbstractSet


def precision_recall_f1[T: Hashable](
    predicted: AbstractSet[T], gold: AbstractSet[T]
) -> tuple[float, float, float]:
    hits = len(predicted & gold)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return precision, recall, f1
