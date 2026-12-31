"""Turn predictions into a report. Same input, same output: no clock, no randomness, no LLM."""

from collections import Counter
from typing import Any

from br_tax_rag.data import Dataset, Question
from br_tax_rag.errors import TAXONOMY_VERSION, Signals, classify
from br_tax_rag.metrics.citations import precision_recall_f1
from br_tax_rag.metrics.retrieval import recall_at_k, reciprocal_rank
from br_tax_rag.metrics.values import extract_values
from br_tax_rag.normalize import LawResolver, article_ids
from br_tax_rag.predictions import Prediction
from br_tax_rag.split import is_linked_to

KS = (5, 10, 20)
FUNNEL = ("retrieved", "in_context", "article", "cited", "values")
SLICE_METRICS = ("doc_recall@5", "doc_f1", "values_recall")


class MissingPredictions(ValueError):
    pass


def _score(
    question: Question,
    prediction: Prediction,
    resolver: LawResolver,
    has_retrieval: bool,
    has_articles: bool,
) -> dict[str, Any]:
    def doc(name: str) -> str:
        return resolver.resolve(name) or name

    def pairs(name: str, article: str | None) -> list[tuple[str, str]]:
        return [(doc(name), n) for n in article_ids(article or "")]

    metrics: dict[str, float] = {}
    funnel: dict[str, bool] = {}
    gold_docs, gold_articles = question.gold_docs, question.gold_articles
    ranked = [doc(r.doc_id) for r in prediction.retrieved]
    context = [r for r in prediction.retrieved if r.in_context]
    empty = not prediction.answer.strip()
    signals: dict[str, bool] = {"empty": empty}

    if gold_docs and has_retrieval:
        for k in KS:
            metrics[f"doc_recall@{k}"] = recall_at_k(ranked, gold_docs, k)
        metrics["doc_mrr"] = reciprocal_rank(ranked, gold_docs)
        funnel["retrieved"] = signals["doc_retrieved"] = bool(set(ranked) & gold_docs)
        in_context = {doc(r.doc_id) for r in context}
        funnel["in_context"] = signals["doc_in_context"] = bool(in_context & gold_docs)
        if gold_articles and has_articles:
            articles = [p for r in prediction.retrieved for p in pairs(r.doc_id, r.article)]
            for k in KS:
                metrics[f"article_recall@{k}"] = recall_at_k(articles, gold_articles, k)
            metrics["article_mrr"] = reciprocal_rank(articles, gold_articles)
            used = {p for r in context for p in pairs(r.doc_id, r.article)}
            funnel["article"] = signals["article_in_context"] = bool(used & gold_articles)

    cited = {doc(c.doc_id) for c in prediction.citations}
    if gold_docs:
        for name, value in zip(
            ("doc_precision", "doc_citation_recall", "doc_f1"),
            precision_recall_f1(cited, gold_docs),
            strict=True,
        ):
            metrics[name] = value
        funnel["cited"] = signals["gold_cited"] = bool(cited & gold_docs)
        cited_articles = {p for c in prediction.citations for p in pairs(c.doc_id, c.article)}
        if gold_articles:
            metrics["article_f1"] = precision_recall_f1(cited_articles, gold_articles)[2]
    known = {resolver.resolve(c.doc_id) for c in prediction.citations}
    signals["invented"] = None in known or (has_retrieval and bool(cited - set(ranked)))

    gold_values = extract_values(question.answer)
    values = extract_values(prediction.answer)
    if gold_values:
        metrics["values_recall"] = len(values & gold_values) / len(gold_values)
        funnel["values"] = signals["values_ok"] = gold_values <= values

    return {
        "id": question.id,
        "metrics": metrics,
        "funnel": funnel,
        "errors": classify(Signals(**signals)),
        "extra_values": sorted(f"{kind}:{v}" for kind, v in values - gold_values),
    }


def _means(rows: list[dict[str, Any]], names: list[str]) -> dict[str, dict[str, float]]:
    result = {}
    for name in names:
        values = [r["metrics"][name] for r in rows if name in r["metrics"]]
        if values:
            result[name] = {"mean": round(sum(values) / len(values), 4), "n": len(values)}
    return result


def _percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))] if ordered else 0.0


def evaluate(
    dataset: Dataset,
    predictions: dict[str, Prediction],
    ids: list[str],
    other_ids: list[str],
) -> dict[str, Any]:
    """Score the questions in ids. other_ids is the other side of the split."""
    missing = sorted(set(ids) - set(predictions))
    if missing:
        raise MissingPredictions(f"{len(missing)} questions without a prediction: {missing[:5]}")
    questions = sorted((q for q in dataset.questions if q.id in set(ids)), key=lambda q: q.id)
    used = [predictions[q.id] for q in questions]
    resolver = LawResolver(dataset.documents, dataset.aliases)
    has_retrieval = any(p.retrieved for p in used)
    has_articles = any(r.article for p in used for r in p.retrieved)
    rows = [
        _score(q, p, resolver, has_retrieval, has_articles)
        for q, p in zip(questions, used, strict=True)
    ]

    names = sorted({name for row in rows for name in row["metrics"]})
    funnel = {}
    for stage in FUNNEL:
        seen = [r["funnel"][stage] for r in rows if stage in r["funnel"]]
        if seen:
            funnel[stage] = {"passed": sum(seen), "of": len(seen)}

    primary = Counter(r["errors"][0] for r in rows if r["errors"])
    every = Counter(e for r in rows for e in r["errors"])

    linked = is_linked_to(dataset.questions, ids, other_ids)
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for question, row in zip(questions, rows, strict=True):
        count = len(question.gold_docs)
        labels = {
            "laws": "none" if not count else "one" if count == 1 else "several",
            "values": "with" if extract_values(question.answer) else "without",
            "link": "linked" if question.id in linked else "independent",
            "theme": question.theme,
        }
        for dimension, label in labels.items():
            groups.setdefault(dimension, {}).setdefault(label, []).append(row)
    # Themes with a handful of questions say nothing.
    groups["theme"] = {k: v for k, v in groups.get("theme", {}).items() if len(v) >= 10}

    latencies = [p.latency_ms for p in used]
    total = sum(p.cost_usd for p in used)
    return {
        "taxonomy_version": TAXONOMY_VERSION,
        "questions": len(rows),
        "excluded_without_reference": sum(not q.gold_docs for q in questions),
        "metrics": _means(rows, names),
        "funnel": funnel,
        "errors": {e: {"primary": primary[e], "any": every[e]} for e in sorted(every)},
        "slices": {
            dimension: {
                label: {"n": len(group), "metrics": _means(group, list(SLICE_METRICS))}
                for label, group in sorted(labels.items())
            }
            for dimension, labels in groups.items()
        },
        "cost": {
            "total_usd": round(total, 6),
            "mean_usd": round(total / len(rows), 6) if rows else 0,
            "latency_p50_ms": _percentile(latencies, 0.5),
            "latency_p95_ms": _percentile(latencies, 0.95),
            "input_tokens": sum(p.input_tokens for p in used),
            "output_tokens": sum(p.output_tokens for p in used),
        },
        "per_question": rows,
    }


def summary(report: dict[str, Any]) -> str:
    lines = [
        f"{report['questions']} questions, "
        f"{report['excluded_without_reference']} without reference",
        "",
        "| metric | mean | n |",
        "|---|---|---|",
        *(f"| {k} | {v['mean']:.4f} | {v['n']} |" for k, v in report["metrics"].items()),
        "",
        "| funnel | passed | of |",
        "|---|---|---|",
        *(f"| {k} | {v['passed']} | {v['of']} |" for k, v in report["funnel"].items()),
        "",
        "| error | primary | any |",
        "|---|---|---|",
        *(f"| {k} | {v['primary']} | {v['any']} |" for k, v in report["errors"].items()),
    ]
    return "\n".join(lines)
