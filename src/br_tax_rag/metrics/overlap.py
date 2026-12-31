"""Word overlap between an answer and the reference answer.

Reference only: it says how alike the words are, not whether the answer is right.
"""

import math
import re
import unicodedata
from collections import Counter

_MAX_ORDER = 4


def _tokens(text: str) -> list[str]:
    # Composed form first: a loose combining accent would split a word in two.
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())


def _lcs(a: list[str], b: list[str]) -> int:
    """Longest common subsequence, one bit per token of a (Hyyrö): answers are long."""
    masks: dict[str, int] = {}
    for i, token in enumerate(a):
        masks[token] = masks.get(token, 0) | 1 << i
    full = state = (1 << len(a)) - 1
    for token in b:
        match = state & masks.get(token, 0)
        state = ((state + match) | (state - match)) & full
    return len(a) - state.bit_count()


def rouge_l(answer: str, reference: str) -> float:
    """F-measure of the longest common subsequence of words."""
    candidate, gold = _tokens(answer), _tokens(reference)
    common = _lcs(candidate, gold)
    if not common:
        return 0.0
    precision, recall = common / len(candidate), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def bleu(answer: str, reference: str) -> float:
    """BLEU of one sentence against one reference, up to 4-grams.

    Orders above 1 are smoothed by adding one (Lin and Och, 2004). An answer shorter than
    4 words uses the orders it has.
    """
    candidate, gold = _tokens(answer), _tokens(reference)
    logs = []
    for order in range(1, min(_MAX_ORDER, len(candidate)) + 1):
        seen, wanted = (
            Counter(tuple(t[i : i + order]) for i in range(len(t) - order + 1))
            for t in (candidate, gold)
        )
        matches, total = (seen & wanted).total(), seen.total()
        if order == 1 and not matches:
            return 0.0
        smooth = 0 if order == 1 else 1
        logs.append(math.log((matches + smooth) / (total + smooth)))
    if not logs:
        return 0.0
    brevity = min(1.0, math.exp(1 - len(gold) / len(candidate)))
    return brevity * math.exp(sum(logs) / len(logs))
