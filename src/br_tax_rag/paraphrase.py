"""Candidates for a rewritten copy: answers that repeat no run of words but sit close to a chunk.

It only lists them for a person to read. It never changes a label.
"""

import statistics
from typing import Any

from br_tax_rag.chunking import split_text
from br_tax_rag.data import DataFormatError
from br_tax_rag.embed import Embedder
from br_tax_rag.index import Index


def find_paraphrases(
    answers: dict[str, str], labels: dict[str, str], index: Index, embedder: Embedder
) -> dict[str, Any]:
    """The clean answers at least as close to a chunk as the median known copy is.

    A long answer is cut like the fixed chunking, and its closest window counts.
    """
    windows = [(q, text[a:b]) for q, text in sorted(answers.items()) for a, b in split_text(text)]
    best: dict[str, tuple[float, int]] = {}  # question -> (similarity, chunk position)
    vectors = embedder.encode([window for _, window in windows])
    for (question, _), vector in zip(windows, vectors, strict=True):
        position, similarity = index.rank(vector)[0]
        if question not in best or similarity > best[question][0]:
            best[question] = (similarity, position)
    known = [similarity for q, (similarity, _) in best.items() if labels[q] != "clean"]
    if not known:
        raise DataFormatError("no copied answer to compare with: no threshold")
    threshold = statistics.median(known)
    close = sorted(
        (-similarity, q, position)
        for q, (similarity, position) in best.items()
        if labels[q] == "clean" and similarity >= threshold
    )
    return {
        "embedder": embedder.name,
        "threshold": threshold,
        "known_copies": len(known),
        "candidates": [
            {
                "id": q,
                "similarity": -negated,
                "doc_id": index.chunks[position].doc_id,
                "chunk": position,
                "answer": answers[q],
                "text": index.chunks[position].text,
            }
            for negated, q, position in close
        ],
    }
