"""Search only: what each question gets back from the index, with no answer yet."""

from collections import Counter

from br_tax_rag.articles import find_headings
from br_tax_rag.bm25 import Bm25, fuse
from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.embed import Embedder
from br_tax_rag.index import Index
from br_tax_rag.predictions import Prediction, Retrieved
from br_tax_rag.rerank import CANDIDATES, Reranker, reorder

LAWS = 20  # the document metrics go up to 20 distinct laws
IN_CONTEXT = 5  # chunks the model reads


def search(
    index: Index,
    questions: list[Question],
    embedder: Embedder,
    keywords: Bm25 | None = None,
    reranker: Reranker | None = None,
    depth: int = 0,
    candidates: int = CANDIDATES,
    context_tokens: int | None = None,
) -> list[tuple[Prediction, list[Chunk]]]:
    """For each question: the row with no answer yet, and the chunks the model would read.

    With keywords, the embedding ranking and the keyword ranking are fused.
    The list goes on until it has LAWS distinct laws and at least depth chunks.
    The model reads the first IN_CONTEXT chunks or, with context_tokens, the first that fit in it.
    """
    queries = embedder.encode([q.text for q in questions])
    texts = [chunk.text for chunk in index.chunks]
    if context_tokens is not None and any(chunk.tokens is None for chunk in index.chunks):
        raise ValueError("the index has no token counts")
    results = []
    for question, query in zip(questions, queries, strict=True):
        found: list[Retrieved] = []
        context: list[Chunk] = []
        laws: set[str] = set()
        used = 0
        full = False
        ranking = index.rank(query)
        if keywords:
            ranking = fuse([[i for i, _ in ranking], keywords.rank(question.text)])
        if reranker:
            order = [i for i, _ in ranking]
            ranking = reorder(reranker, question.text, texts, order, candidates)
        for position, score in ranking:
            chunk = index.chunks[position]
            if not full:
                if context_tokens is None:
                    full = len(context) == IN_CONTEXT
                else:
                    used += chunk.tokens or 0
                    full = used > context_tokens
                if not full:
                    context.append(chunk)
            found.append(
                Retrieved(
                    doc_id=chunk.doc_id,
                    articles=chunk.articles,
                    score=score,
                    in_context=not full,
                    tokens=chunk.tokens,
                )
            )
            laws.add(chunk.doc_id)
            still_reading = context_tokens is not None and not full
            if len(laws) >= LAWS and len(found) >= depth and not still_reading:
                break
        row = Prediction(question_id=question.id, retrieved=found, answer="", citations=[])
        results.append((row, context))
    return results


def retrieve(
    index: Index,
    questions: list[Question],
    embedder: Embedder,
    keywords: Bm25 | None = None,
    reranker: Reranker | None = None,
    depth: int = 0,
    candidates: int = CANDIDATES,
    context_tokens: int | None = None,
) -> list[Prediction]:
    found = search(
        index, questions, embedder, keywords, reranker, depth, candidates, context_tokens
    )
    return [row for row, _ in found]


def _article_text(
    chunk: Chunk, start: int, headings: list[tuple[int, str | None]], end: int
) -> Counter[tuple[str, str]]:
    """How many characters of each article of its document the passage holds from start on."""
    held: Counter[tuple[str, str]] = Counter()
    ends = [*(position for position, _ in headings[1:]), end][: len(headings)]
    for (position, number), following in zip(headings, ends, strict=True):
        overlap = min(following, start + len(chunk.text) - chunk.head) - max(position, start)
        if number and overlap > 0:
            held[(chunk.doc_id, number)] += overlap
    return held


def oracle_context(
    question: Question,
    chunks: list[Chunk],
    documents: dict[str, str],
    searched: list[Chunk],
    size: int = IN_CONTEXT,
    located: dict[str, list[tuple[int, str | None]]] | None = None,
) -> list[Chunk]:
    """A control: the passages that hold the cited articles, completed with the searched ones.

    An article counts as read with at least half of what its fullest passage holds: a passage
    where it only begins does not. Without any cited article, the searched context is kept.
    located has the article positions when the structure of the laws gives them (v2).
    """
    cited = {doc_id for doc_id, _ in question.gold_articles}
    headings = {
        d: located[d] if located else find_headings(documents[d]) for d in cited if d in documents
    }
    held: list[tuple[Chunk, Counter[tuple[str, str]]]] = []
    start: dict[str, int] = {}
    for chunk in chunks:
        if chunk.doc_id not in headings:
            continue
        text = documents[chunk.doc_id]
        at = chunk.start
        if at is None:  # an index of v1: its chunks are in the order of the text
            at = start[chunk.doc_id] = text.index(chunk.text, start.get(chunk.doc_id, -1) + 1)
        found = _article_text(chunk, at, headings[chunk.doc_id], len(text))
        held.append((chunk, found))
    fullest = {a: max((found[a] for _, found in held), default=0) for a in question.gold_articles}
    wanted = {a for a, most in fullest.items() if most}

    def gain(found: Counter[tuple[str, str]]) -> tuple[int, int]:
        enough = [a for a in wanted if 2 * found[a] >= fullest[a]]
        return len(enough), sum(found[a] for a in wanted)

    chosen: list[Chunk] = []
    while wanted and len(chosen) < size:
        best, found = max(held, key=lambda item: gain(item[1]))
        chosen.append(best)
        wanted -= {a for a in wanted if 2 * found[a] >= fullest[a]}
    if not chosen:
        return searched
    return chosen + [c for c in searched if c not in chosen][: size - len(chosen)]
