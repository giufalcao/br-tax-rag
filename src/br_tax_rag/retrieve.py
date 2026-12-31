"""Search only: what each question gets back from the index, with no answer yet."""

from br_tax_rag.data import Question
from br_tax_rag.embed import Embedder
from br_tax_rag.index import Index
from br_tax_rag.predictions import Prediction, Retrieved

LAWS = 20  # the document metrics go up to 20 distinct laws
IN_CONTEXT = 5  # chunks the model reads


def retrieve(index: Index, questions: list[Question], embedder: Embedder) -> list[Prediction]:
    queries = embedder.encode([q.text for q in questions])
    predictions = []
    for question, query in zip(questions, queries, strict=True):
        found: list[Retrieved] = []
        laws: set[str] = set()
        for chunk, score in index.search(query):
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
        predictions.append(
            Prediction(question_id=question.id, retrieved=found, answer="", citations=[])
        )
    return predictions
