"""Turn predictions into a report. Same input, same output: no clock, no randomness, no LLM."""

import logging
import math
from collections import Counter
from collections.abc import Collection, Hashable, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from br_tax_rag.copied import LABELS, LEAKED
from br_tax_rag.data import Dataset, Question
from br_tax_rag.errors import TAXONOMY_VERSION, Signals, classify
from br_tax_rag.metrics.citations import precision_recall_f1
from br_tax_rag.metrics.overlap import bleu, rouge_l
from br_tax_rag.metrics.retrieval import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    recall_within_budget,
    reciprocal_rank,
)
from br_tax_rag.metrics.values import conflicts, extract_values
from br_tax_rag.normalize import LawResolver, article_ids
from br_tax_rag.predictions import InvalidPredictions, Prediction
from br_tax_rag.split import is_linked_to

logger = logging.getLogger("br_tax_rag")

KS = (5, 10, 20)
FUNNEL = ("retrieved", "in_context", "article", "cited", "values")
SLICE_METRICS = ("doc_recall@5", "doc_f1", "values_recall")
AT_K = (
    ("recall", recall_at_k),
    ("hit", hit_at_k),
    ("precision", precision_at_k),
    ("ndcg", ndcg_at_k),
)


class MissingPredictions(ValueError):
    pass


def _ranking_metrics[T: Hashable](
    level: str, chunks: Sequence[Collection[T]], gold: AbstractSet[T]
) -> dict[str, float]:
    at_k = {f"{level}_{name}@{k}": metric(chunks, gold, k) for name, metric in AT_K for k in KS}
    return {**at_k, f"{level}_mrr": reciprocal_rank(chunks, gold)}


def _score(
    question: Question,
    prediction: Prediction,
    resolver: LawResolver,
    has_retrieval: bool,
    budget: int | None,
) -> dict[str, Any]:
    def doc(name: str) -> str:
        return resolver.resolve(name) or name

    def pairs(name: str, article: str | None) -> list[tuple[str, str]]:
        return [(doc(name), n) for n in article_ids(article or "")]

    metrics: dict[str, float] = {
        "rouge_l": rouge_l(prediction.answer, question.answer),
        "bleu": bleu(prediction.answer, question.answer),
    }
    funnel: dict[str, bool] = {}
    complete: dict[str, bool] = {}  # document stages: every gold document got through
    gold_docs, gold_articles = question.gold_docs, question.gold_articles
    ranked = [doc(r.doc_id) for r in prediction.retrieved]
    context = [r for r in prediction.retrieved if r.in_context]
    empty = not prediction.answer.strip()
    signals: dict[str, bool] = {"empty": empty}

    if gold_docs and has_retrieval:
        # By law, not by chunk: how small the chunks are must not change the document scores.
        laws = [[d] for d in dict.fromkeys(ranked)]
        metrics |= _ranking_metrics("doc", laws, gold_docs)
        funnel["retrieved"] = signals["doc_retrieved"] = bool(set(ranked) & gold_docs)
        complete["retrieved"] = signals["all_docs_retrieved"] = gold_docs <= set(ranked)
        in_context = {doc(r.doc_id) for r in context}
        complete["in_context"] = gold_docs <= in_context
        funnel["in_context"] = signals["doc_in_context"] = bool(in_context & gold_docs)
        if gold_articles:
            chunks = [
                [p for a in r.articles for p in pairs(r.doc_id, a)] for r in prediction.retrieved
            ]
            metrics |= _ranking_metrics("article", chunks, gold_articles)
            if budget is not None:
                tokens = [r.tokens for r in prediction.retrieved if r.tokens is not None]
                metrics["article_recall_budget"] = recall_within_budget(
                    chunks, tokens, gold_articles, budget
                )
            used = {p for r in context for a in r.articles for p in pairs(r.doc_id, a)}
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
        complete["cited"] = signals["all_gold_cited"] = gold_docs <= cited
        cited_articles = {p for c in prediction.citations for p in pairs(c.doc_id, c.article)}
        if gold_articles:
            metrics["article_f1"] = precision_recall_f1(cited_articles, gold_articles)[2]
    resolved = {resolver.resolve(c.doc_id) for c in prediction.citations}
    ambiguous = sum(resolver.is_ambiguous(c.doc_id) for c in prediction.citations)
    signals["outside_corpus"] = any(
        resolver.resolve(c.doc_id) is None and not resolver.is_ambiguous(c.doc_id)
        for c in prediction.citations
    )
    signals["invented"] = has_retrieval and bool(resolved - {None} - set(ranked))

    gold_values = extract_values(question.answer)
    values = extract_values(prediction.answer)
    stated = {"stated": 0, "in_gold": 0}
    if gold_values:
        stated = {"stated": len(values), "in_gold": len(values & gold_values)}
        metrics["values_recall"] = len(values & gold_values) / len(gold_values)
        funnel["values"] = signals["values_ok"] = gold_values <= values
        signals["conflicting_value"] = conflicts(values, gold_values)

    return {
        "id": question.id,
        "metrics": metrics,
        "funnel": funnel,
        "complete": complete,
        "errors": classify(Signals(**signals)),
        "ambiguous_citations": ambiguous,
        "values_stated": stated,
        "extra_values": sorted(f"{kind}:{v}" for kind, v in values - gold_values),
    }


def _means(rows: list[dict[str, Any]], names: list[str]) -> dict[str, dict[str, float]]:
    result = {}
    for name in names:
        values = [r["metrics"][name] for r in rows if name in r["metrics"]]
        if values:
            result[name] = {"mean": round(sum(values) / len(values), 4), "n": len(values)}
    return result


def _without_leak(
    rows: list[dict[str, Any]], names: list[str], labels: dict[str, str]
) -> dict[str, dict[str, float]]:
    return _means([r for r in rows if labels[r["id"]] not in LEAKED], names)


def _copy_summary(
    rows: list[dict[str, Any]], names: list[str], labels: dict[str, str]
) -> dict[str, Any]:
    counts = Counter(labels[r["id"]] for r in rows)
    return {
        "copy_counts": {label: counts[label] for label in LABELS},
        "metrics_without_leak": _without_leak(rows, names, labels),
    }


def _leak_table(report: dict[str, Any]) -> list[str]:
    if "metrics_without_leak" not in report:
        return []
    lower = report.get("metrics_without_leak_25", {})
    counts = ", ".join(f"{label} {n}" for label, n in report["copy_counts"].items())
    return [
        "| metric without leak and unreviewed | mean | n | mean, copied from 25% | n |",
        "|---" * 5 + "|",
        *(
            f"| {name} | {v['mean']:.4f} | {v['n']} | "
            + (f"{lower[name]['mean']:.4f} | {lower[name]['n']} |" if name in lower else "- | 0 |")
            for name, v in report["metrics_without_leak"].items()
        ),
        f"answers by how they were copied: {counts}",
        "",
    ]


def _mean_articles(used: list[Prediction]) -> float | None:
    """How wide the labels are: over-wide ones raise recall without finding anything better."""
    widths = [
        len({n for article in chunk.articles for n in article_ids(article)})
        for prediction in used
        for chunk in prediction.retrieved
    ]
    return round(sum(widths) / len(widths), 4) if widths else None


def _mean_laws(used: list[Prediction], resolver: LawResolver) -> float | None:
    """A list too short to reach k distinct laws lowers the document scores at that k."""
    counts = [
        len({resolver.resolve(c.doc_id) or c.doc_id for c in prediction.retrieved})
        for prediction in used
        if prediction.retrieved
    ]
    return round(sum(counts) / len(counts), 4) if counts else None


def _percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1] if ordered else 0.0  # nearest rank


def _check_budget(used: list[Prediction], budget: int) -> None:
    if any(r.tokens is None for p in used for r in p.retrieved):
        raise InvalidPredictions("no token counts: retrieve from an index of v2")
    short = sum(0 < sum(r.tokens or 0 for r in p.retrieved) < budget for p in used)
    if short:
        logger.warning(
            "%d questions have fewer tokens retrieved than the budget: raise --depth", short
        )


def evaluate(
    dataset: Dataset,
    predictions: dict[str, Prediction],
    ids: list[str],
    other_ids: list[str],
    closed_book: bool = False,
    budget: int | None = None,
    copy: dict[str, str] | None = None,
    copy_25: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score the questions in ids. other_ids is the other side of the split.

    closed_book is for a system without search: retrieval is left out of the report.
    Otherwise retrieving nothing scores zero.
    copy and copy_25 label how much of each answer is copied, with the threshold at 50% and 25%.
    """
    missing = sorted(set(ids) - set(predictions))
    if missing:
        raise MissingPredictions(f"{len(missing)} questions without a prediction: {missing[:5]}")
    questions = sorted((q for q in dataset.questions if q.id in set(ids)), key=lambda q: q.id)
    used = [predictions[q.id] for q in questions]
    resolver = LawResolver(dataset.documents, dataset.aliases, dataset.titles)
    searched = [p.question_id for p in used if p.retrieved]
    if closed_book and searched:
        raise InvalidPredictions(
            f"closed book, but {len(searched)} predictions have retrieved items: {searched[:5]}"
        )
    if budget is not None:
        _check_budget(used, budget)
    rows = [
        _score(q, p, resolver, not closed_book, budget)
        for q, p in zip(questions, used, strict=True)
    ]

    names = sorted({name for row in rows for name in row["metrics"]})
    funnel = {}
    for stage in FUNNEL:
        seen = [r["funnel"][stage] for r in rows if stage in r["funnel"]]
        if seen:
            funnel[stage] = {"passed": sum(seen), "of": len(seen)}
            every_doc = [r["complete"][stage] for r in rows if stage in r["complete"]]
            if every_doc:
                funnel[stage] = {"passed": sum(seen), "all": sum(every_doc), "of": len(seen)}

    if copy is not None:
        for row in rows:
            row["copy"] = copy[row["id"]]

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
        }
        for dimension, label in labels.items():
            groups.setdefault(dimension, {}).setdefault(label, []).append(row)
        if copy is not None:
            groups.setdefault("copy", {}).setdefault(copy[question.id], []).append(row)
    latencies = [p.latency_ms for p in used]
    total = sum(p.cost_usd for p in used)
    return {
        "taxonomy_version": TAXONOMY_VERSION,
        **({} if budget is None else {"token_budget": budget}),
        "mode": "closed_book" if closed_book else "retrieval",
        "questions": len(rows),
        "excluded_without_reference": sum(not q.gold_docs for q in questions),
        "excluded_without_article_reference": sum(not q.gold_articles for q in questions),
        "mean_articles_per_chunk": _mean_articles(used),
        "mean_laws_retrieved": _mean_laws(used, resolver),
        "metrics": _means(rows, names),
        **({} if copy is None else _copy_summary(rows, names, copy)),
        **(
            {}
            if copy_25 is None
            else {"metrics_without_leak_25": _without_leak(rows, names, copy_25)}
        ),
        "ambiguous_citations": sum(r["ambiguous_citations"] for r in rows),
        "values_stated": {
            key: sum(r["values_stated"][key] for r in rows) for key in ("stated", "in_gold")
        },
        "insufficient_answers": sum(p.insufficient for p in used),
        "funnel": funnel,
        "errors": {e: {"primary": primary[e], "any": every[e]} for e in sorted(every)},
        "slices": {
            dimension: {
                label: {
                    "n": len(group),
                    # How much was copied matters for every metric.
                    "metrics": _means(group, names if dimension == "copy" else list(SLICE_METRICS)),
                }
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
            "reasoning_tokens": sum(p.reasoning_tokens for p in used),
        },
        "per_question": rows,
    }


def summary(report: dict[str, Any]) -> str:
    slices = [
        " | ".join(
            (
                f"| {dimension}={label}",
                str(group["n"]),
                *(
                    f"{group['metrics'][m]['mean']:.4f}" if m in group["metrics"] else "-"
                    for m in SLICE_METRICS
                ),
            )
        )
        + " |"
        for dimension, labels in report["slices"].items()
        for label, group in labels.items()
    ]
    width = report["mean_articles_per_chunk"]
    widths = [] if width is None else [f"mean articles per retrieved chunk: {width}"]
    laws = report["mean_laws_retrieved"]
    widths += [] if laws is None else [f"mean distinct laws retrieved: {laws}"]
    lines = [
        *_leak_table(report),
        f"mode: {report['mode']}",
        f"{report['questions']} questions, "
        f"{report['excluded_without_reference']} without reference, "
        f"{report['excluded_without_article_reference']} without article reference",
        *widths,
        "",
        "| metric | mean | n |",
        "|---|---|---|",
        *(f"| {k} | {v['mean']:.4f} | {v['n']} |" for k, v in report["metrics"].items()),
        "rouge_l and bleu: word overlap, for reference only, not a quality score",
        f"values stated that are in the gold answer: {report['values_stated']['in_gold']} "
        f"of {report['values_stated']['stated']}",
        f"answers saying the information is not enough: {report['insufficient_answers']}",
        f"ambiguous citations: {report['ambiguous_citations']}",
        "",
        "| funnel | passed (any gold) | all gold documents | of |",
        "|---|---|---|---|",
        *(
            f"| {k} | {v['passed']} | {v.get('all', '-')} | {v['of']} |"
            for k, v in report["funnel"].items()
        ),
        "",
        "| error | primary | any |",
        "|---|---|---|",
        *(f"| {k} | {v['primary']} | {v['any']} |" for k, v in report["errors"].items()),
        "",
        "| cost and latency | value |",
        "|---|---|",
        *(f"| {k} | {v} |" for k, v in report["cost"].items()),
        "",
        f"| slice | n | {' | '.join(SLICE_METRICS)} |",
        "|---" * (len(SLICE_METRICS) + 2) + "|",
        *slices,
    ]
    return "\n".join(lines)
