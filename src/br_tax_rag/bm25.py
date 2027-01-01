"""Keyword ranking (BM25) and its fusion with another ranking. The values are fixed defaults."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

K1, B = 1.5, 0.75
RRF_K = 60


def words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.lower())
    return re.findall(r"[a-z0-9]+", "".join(c for c in plain if not unicodedata.combining(c)))


class Bm25:
    def __init__(self, texts: list[str]) -> None:
        counts = [Counter(words(text)) for text in texts]
        lengths = [sum(c.values()) for c in counts]
        mean = sum(lengths) / len(lengths) if lengths else 0
        self._norms = [K1 * (1 - B + B * n / mean) if mean else K1 for n in lengths]
        self._postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, count in enumerate(counts):
            for word, times in count.items():
                self._postings[word].append((position, times))

    def rank(self, query: str) -> list[int]:
        """The positions of the texts that share a word with the query, best first."""
        total = len(self._norms)
        scores: defaultdict[int, float] = defaultdict(float)
        for word in sorted(set(words(query))):
            found = self._postings.get(word, [])
            rarity = math.log(1 + (total - len(found) + 0.5) / (len(found) + 0.5))
            for position, times in found:
                scores[position] += rarity * times * (K1 + 1) / (times + self._norms[position])
        return sorted(scores, key=lambda position: (-scores[position], position))


def fuse(rankings: list[list[int]]) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each ranking adds 1 / (60 + rank). Best first."""
    scores: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] += 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
