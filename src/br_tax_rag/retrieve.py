"""Search only: what each question gets back from the index, with no answer yet."""

from br_tax_rag.bm25 import Bm25, fuse
from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.embed import Embedder
from br_tax_rag.index import Index
from br_tax_rag.predictions import Prediction, Retrieved
from br_tax_rag.rerank import Reranker, reorder

LAWS = 20  # the document metrics go up to 20 distinct laws
IN_CONTEXT = 5  # chunks the model reads


def search(
    index: Index,
    questions: list[Question],
    embedder: Embedder,
    keywords: Bm25 | None = None,
    reranker: Reranker | None = None,
) -> list[tuple[Prediction, list[Chunk]]]:
    """For each question: the row with no answer yet, and the chunks the model would read.

    With keywords, the embedding ranking and the keyword ranking are fused.
    """
    queries = embedder.encode([q.text for q in questions])
    texts = [chunk.text for chunk in index.chunks]
    results = []
    for question, query in zip(questions, queries, strict=True):
        found: list[Retrieved] = []
        context: list[Chunk] = []
        laws: set[str] = set()
        ranking = index.rank(query)
        if keywords:
            ranking = fuse([[i for i, _ in ranking], keywords.rank(question.text)])
        if reranker:
            ranking = reorder(reranker, question.text, texts, [i for i, _ in ranking])
        for position, score in ranking:
            chunk = index.chunks[position]
            if len(context) < IN_CONTEXT:
                context.append(chunk)
            found.append(
                Retrieved(
                    doc_id=chunk.doc_id,
                    articles=chunk.articles,
                    score=score,
                    in_context=len(found) < IN_CONTEXT,
                )
            )
            laws.add(chunk.doc_id)
            if len(laws) == LAWS:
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
) -> list[Prediction]:
    return [row for row, _ in search(index, questions, embedder, keywords, reranker)]


def oracle_context(
    question: Question, chunks: list[Chunk], searched: list[Chunk], size: int = IN_CONTEXT
) -> list[Chunk]:
    """A control: the passages that carry the cited articles, completed with the searched ones.

    Without a passage for any cited article, the searched context is returned as it was.
    """
    wanted = set(question.gold_articles)
    cover = [(c, {(c.doc_id, a) for a in c.articles}) for c in chunks]
    chosen: list[Chunk] = []
    while wanted and len(chosen) < size:
        best, carried = max(cover, key=lambda item: len(item[1] & wanted), default=(None, set()))
        if best is None or not carried & wanted:
            break
        chosen.append(best)
        wanted -= carried
    if not chosen:
        return searched
    return chosen + [c for c in searched if c not in chosen][: size - len(chosen)]
