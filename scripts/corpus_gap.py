"""Why do the same searches score lower on the v2.0 corpus? Reproduces experiments/05.

    uv run python scripts/corpus_gap.py

Reads the development split only and calls no paid API. It needs both corpora downloaded, the v1.1
index and the v2.0 fixed-window index, and the predictions of `retrieve` on both:
data/predictions-rerank20-hybrid-dev.jsonl (v1.1) and data/v2run/pred-current.jsonl (v2.0).
"""

import json
import re
import statistics
from pathlib import Path

from br_tax_rag.bm25 import Bm25
from br_tax_rag.cli import EMBEDDERS
from br_tax_rag.data import Question, load_dataset, load_split
from br_tax_rag.data_v2 import load_v2
from br_tax_rag.embed import load_embedder
from br_tax_rag.index import Index
from br_tax_rag.retrieve import search

OUT = Path("experiments/05-corpus-gap.json")
REVOKED = "Decreto nº 3.000"  # the 1999 regulation, replaced in 2018


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def kept(old: list[str], new: list[str]) -> float:
    """Share of the old text, in blocks of 8 words, that is also in the new one."""
    blocks = {tuple(old[i : i + 8]) for i in range(0, max(0, len(old) - 7), 8)}
    found = {tuple(new[i : i + 8]) for i in range(max(0, len(new) - 7))}
    return len(blocks & found) / len(blocks) if blocks else 0.0


def recall(ranked: list[tuple[str, list[str]]], question: Question) -> dict[str, float]:
    """Recall in the first 5 passages, of documents and of (document, article) pairs."""
    docs = {doc for doc, _ in ranked[:5]}
    articles = {(doc, article) for doc, found in ranked[:5] for article in found}
    return {
        "doc": len(docs & question.gold_docs) / len(question.gold_docs),
        "article": len(articles & question.gold_articles) / len(question.gold_articles),
    }


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: round(statistics.mean(row[name] for row in rows), 3) for name in rows[0]}


def stored(path: str) -> dict[str, list[tuple[str, list[str]]]]:
    rows = map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())
    return {
        row["question_id"]: [(c["doc_id"], c["articles"]) for c in row["retrieved"]] for row in rows
    }


def main() -> None:
    v1 = load_dataset(Path("data/raw"))
    v2 = load_v2(Path("data/v2"))[0]
    dev = set(load_split(Path("configs/split.json"))["dev"])
    first = {q.id: q for q in v1.questions}
    second = {q.id: q for q in v2.questions}
    ids = sorted(i for i in dev if first[i].gold_articles and second[i].gold_articles)

    # 1. Is it the ruler? Score each system's predictions with both sets of references.
    searches = {
        "v1.1 search": stored("data/predictions-rerank20-hybrid-dev.jsonl"),
        "v2.0 search": stored("data/v2run/pred-current.jsonl"),
    }
    ruler = {
        f"{name}, {version} references": mean([recall(rows[i], refs[i]) for i in ids])
        for name, rows in searches.items()
        for version, refs in (("v1.1", first), ("v2.0", second))
    }

    # 2. Is it the reading? Search only the documents whose text is about the same in both.
    shared = set(v1.documents) & set(v2.documents)
    sizes = {d: (len(words(v1.documents[d])), len(words(v2.documents[d]))) for d in shared}
    alike = {
        d
        for d, (old, new) in sizes.items()
        if 0.8 <= new / max(old, 1) <= 1.25
        and kept(words(v1.documents[d]), words(v2.documents[d])) >= 0.5
    }
    inside = [
        i
        for i in ids
        if first[i].gold_docs == second[i].gold_docs
        and first[i].gold_articles == second[i].gold_articles
        and second[i].gold_docs <= alike
    ]
    indexes = {
        "v1.1": (Index.load(Path("data/index")), first, v1.documents),
        "v2.0": (Index.load(Path("data/index-v2-fixed")), second, v2.documents),
    }
    embedder = load_embedder(EMBEDDERS["bge-m3"])

    def searched(version: str, drop: set[str], asked: list[str]) -> dict[str, float]:
        index, refs, _ = indexes[version]
        index = index.without(drop)
        found = search(
            index, [refs[i] for i in asked], embedder, Bm25([c.text for c in index.chunks])
        )
        return mean(
            [
                recall([(c.doc_id, c.articles) for c in row.retrieved], refs[row.question_id])
                for row, _ in found
            ]
        )

    reading = {
        version: searched(version, set(documents) - alike, inside)
        for version, (_, _, documents) in indexes.items()
    }

    # 3. What changed in the corpus, and how much of the drop do those documents explain?
    grown = {d for d, (old, new) in sizes.items() if old < 1000 and new > 3 * old}
    cited = set().union(*(second[i].gold_docs for i in dev))
    report = {
        "questions": len(ids),
        "ruler": ruler,
        "same_text": {"documents": len(alike), "questions": len(inside), **reading},
        "grown": {
            "under_1000_words_and_now_over_3_times_longer": len(grown),
            "of_which_cited_by_development_questions": len(grown & cited),
        },
        "v2_search_without_reranker": {
            "as_it_is": searched("v2.0", set(), ids),
            "without_the_revoked_regulation": searched("v2.0", {REVOKED}, ids),
            "without_the_grown_documents_never_cited": searched("v2.0", grown - cited, ids),
        },
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
