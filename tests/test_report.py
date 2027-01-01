import json
import math
from pathlib import Path

import pytest

from br_tax_rag.cli import main
from br_tax_rag.data import Dataset, Question
from br_tax_rag.predictions import Citation, InvalidPredictions, Prediction, Retrieved
from br_tax_rag.report import MissingPredictions, evaluate, summary

GOLD = Question(
    id="001",
    text="?",
    answer="O limite é R$ 100,00.",
    gold_docs={"Lei nº 1"},
    gold_articles={("Lei nº 1", "8")},
    links=("002",),
)
NO_REFERENCE = Question(
    id="002", text="?", answer="Sim.", gold_docs=set(), gold_articles=set(), links=()
)
DATASET = Dataset(
    questions=[GOLD, NO_REFERENCE],
    documents={"Lei nº 1": "x", "Lei nº 2": "y"},
    aliases={},
)
PERFECT = {
    "001": Prediction(
        question_id="001",
        retrieved=[Retrieved(doc_id="Lei nº 1", articles=["8º"], score=1, in_context=True)],
        answer="O limite é R$ 100,00.",
        citations=[Citation(doc_id="Lei 1", article="8")],
        cost_usd=0.5,
        latency_ms=10,
    ),
    "002": Prediction(question_id="002", retrieved=[], answer="Sim.", citations=[]),
}


def test_perfect_answers_score_one() -> None:
    report = evaluate(DATASET, PERFECT, ids=["001", "002"], other_ids=[])
    metrics = report["metrics"]
    assert {k: v["mean"] for k, v in metrics.items()} == {k: 1.0 for k in metrics}
    assert metrics["doc_recall@5"]["n"] == 1
    assert report["errors"] == {}
    assert report["excluded_without_reference"] == 1
    assert report["cost"]["total_usd"] == 0.5


def test_empty_answers_score_zero_and_are_classified() -> None:
    empty = {i: Prediction(question_id=i, retrieved=[], answer="", citations=[]) for i in PERFECT}
    empty["001"] = Prediction(
        question_id="001",
        retrieved=[Retrieved(doc_id="Lei nº 2", score=1, in_context=True)],
        answer="",
        citations=[],
    )
    report = evaluate(DATASET, empty, ids=["001", "002"], other_ids=[])
    assert report["metrics"]["doc_f1"]["mean"] == 0
    assert report["metrics"]["values_recall"]["mean"] == 0
    assert report["metrics"]["article_recall@5"] == {"mean": 0, "n": 1}
    assert report["errors"] == {
        "generation.empty": {"primary": 1, "any": 2},
        "retrieval.doc_missed": {"primary": 1, "any": 1},
    }
    assert report["funnel"]["retrieved"] == {"passed": 0, "all": 0, "of": 1}


def closed_book(citations: list[Citation]) -> dict[str, Prediction]:
    answer = Prediction(question_id="001", retrieved=[], answer="R$ 100", citations=citations)
    return {**PERFECT, "001": answer}


def test_closed_book_has_no_retrieval_metrics_and_flags_invented_laws() -> None:
    closed = closed_book([Citation(doc_id="Lei nº 999")])
    report = evaluate(DATASET, closed, ids=["001", "002"], other_ids=[], closed_book=True)
    assert report["mode"] == "closed_book"
    assert "doc_recall@5" not in report["metrics"]
    assert "article_recall@5" not in report["metrics"]
    assert "retrieved" not in report["funnel"]
    assert report["errors"]["citation.outside_corpus"]["primary"] == 1
    assert "citation.invented" not in report["errors"]


def test_a_run_that_retrieves_nothing_scores_zero_in_retrieval() -> None:
    nothing = closed_book([Citation(doc_id="Lei nº 1")])
    report = evaluate(DATASET, nothing, ids=["001", "002"], other_ids=[])
    assert report["mode"] == "retrieval"
    for name in ("doc_recall@5", "doc_mrr", "article_recall@5", "article_mrr"):
        assert report["metrics"][name] == {"mean": 0, "n": 1}
    assert report["funnel"]["article"] == {"passed": 0, "of": 1}
    assert report["errors"]["retrieval.doc_missed"]["primary"] == 1
    assert report["errors"]["citation.invented"]["any"] == 1


def test_closed_book_rejects_retrieved_items() -> None:
    with pytest.raises(InvalidPredictions, match="001"):
        evaluate(DATASET, PERFECT, ids=["001", "002"], other_ids=[], closed_book=True)


def test_summary_shows_mode_cost_latency_and_slices() -> None:
    text = summary(evaluate(DATASET, PERFECT, ids=["001", "002"], other_ids=[]))
    assert "mode: retrieval" in text
    assert "| total_usd | 0.5 |" in text
    assert "| latency_p95_ms | 10.0 |" in text
    assert "| slice | n | doc_recall@5 | doc_f1 | values_recall |" in text
    assert "| laws=one | 1 | 1.0000 | 1.0000 | 1.0000 |" in text
    assert "| laws=none | 1 | - | - | - |" in text


def test_slices_separate_linked_questions() -> None:
    report = evaluate(DATASET, PERFECT, ids=["001"], other_ids=["002"])
    assert report["slices"]["link"]["linked"]["n"] == 1


def test_missing_prediction_is_an_error() -> None:
    with pytest.raises(MissingPredictions, match="002"):
        evaluate(DATASET, {"001": PERFECT["001"]}, ids=["001", "002"], other_ids=[])


def test_command_writes_the_same_report_twice(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["001"], "test": ["002"]}))
    rows = tmp_path / "p.jsonl"
    rows.write_text(
        json.dumps({"question_id": "001", "retrieved": [], "answer": "a", "citations": []})
    )
    args = ["evaluate", str(rows), "--data", str(data_dir), "--split-file", str(split)]
    for name in ("a.json", "b.json"):
        main([*args, "--split", "dev", "--out", str(tmp_path / name)])
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert "doc_f1" in capsys.readouterr().out


def test_test_split_needs_a_milestone(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["evaluate", "p.jsonl", "--split", "test", "--data", str(data_dir)])


def question(number: str, docs: set[str], articles: set[tuple[str, str]], answer: str) -> Question:
    return Question(
        id=number, text="?", answer=answer, gold_docs=docs, gold_articles=articles, links=()
    )


LAWS = Dataset(
    questions=[
        question("001", {"Lei nº 1", "Lei nº 2"}, {("Lei nº 1", "8")}, "R$ 100 e 10%"),
    ],
    documents={f"Lei nº {n}": str(n) for n in range(1, 5)},
    aliases={},
)


NOTHING = Prediction(question_id="001", retrieved=[], answer="x", citations=[])


def chunk(doc_id: str, article: str | None = None, in_context: bool = True) -> Retrieved:
    articles = [article] if article else []
    return Retrieved(doc_id=doc_id, articles=articles, score=1, in_context=in_context)


def score(
    retrieved: list[Retrieved], answer: str = "R$ 100 e 10%", cited: tuple[str, ...] = ()
) -> dict:
    prediction = Prediction(
        question_id="001",
        retrieved=retrieved,
        answer=answer,
        citations=[Citation(doc_id=d) for d in cited],
    )
    return evaluate(LAWS, {"001": prediction}, ids=["001"], other_ids=[])


def errors(report: dict) -> list[str]:
    return report["per_question"][0]["errors"]


BOTH = [chunk("Lei nº 1", "8"), chunk("Lei nº 2")]


def test_one_of_two_documents_is_partial() -> None:
    report = score([chunk("Lei nº 1", "8")], cited=("Lei nº 1",))
    assert errors(report) == ["retrieval.doc_partial", "citation.partial"]
    assert report["funnel"]["retrieved"] == {"passed": 1, "all": 0, "of": 1}
    assert report["funnel"]["cited"] == {"passed": 1, "all": 0, "of": 1}
    assert score(BOTH, cited=("Lei nº 1", "Lei nº 2"))["funnel"]["retrieved"]["all"] == 1


@pytest.mark.parametrize(
    ("answer", "category", "extra"),
    [
        ("R$ 100", "generation.missing_value", []),
        ("R$ 100 e 20%", "generation.wrong_value", ["percent:20"]),
    ],
)
def test_missing_and_wrong_values(answer: str, category: str, extra: list[str]) -> None:
    report = score(BOTH, answer, cited=("Lei nº 1", "Lei nº 2"))
    assert errors(report) == [category]
    assert report["per_question"][0]["extra_values"] == extra
    assert report["per_question"][0]["metrics"]["values_recall"] == 0.5


def test_citing_what_was_not_retrieved_is_invented() -> None:
    report = score(BOTH, cited=("Lei nº 1", "Lei nº 2", "Lei nº 3"))
    assert errors(report) == ["citation.invented"]


def test_retrieved_but_left_out_of_the_context() -> None:
    hidden = [chunk("Lei nº 1", "8", False), chunk("Lei nº 2", None, False)]
    report = score([*hidden, chunk("Lei nº 3")])
    assert "retrieval.cut_off" in errors(report)
    assert report["funnel"]["in_context"] == {"passed": 0, "all": 0, "of": 1}
    assert report["funnel"]["article"]["passed"] == 0


def test_article_outside_the_context() -> None:
    report = score([chunk("Lei nº 1", "8", False), chunk("Lei nº 1"), chunk("Lei nº 2")])
    assert "retrieval.article_missed" in errors(report)


def test_unlabelled_chunks_keep_their_rank() -> None:
    ranked = [chunk("Lei nº 3") for _ in range(9)] + [chunk("Lei nº 1", "8")]
    metrics = score(ranked)["per_question"][0]["metrics"]
    assert metrics["article_recall@5"] == 0
    assert metrics["article_mrr"] == 0.1
    assert metrics["article_ndcg@20"] == pytest.approx(1 / math.log2(11))


def test_article_f1_compares_cited_articles() -> None:
    prediction = Prediction(
        question_id="001",
        retrieved=[],
        answer="x",
        citations=[Citation(doc_id="Lei 1", article="8"), Citation(doc_id="Lei 1", article="9")],
    )
    report = evaluate(LAWS, {"001": prediction}, ids=["001"], other_ids=[])
    assert report["metrics"]["article_f1"]["mean"] == round(2 / 3, 4)


def test_percentiles_are_nearest_rank() -> None:
    ids = [f"{n:03}" for n in range(1, 101)]
    dataset = Dataset(
        questions=[question(i, set(), set(), "Sim.") for i in ids], documents={}, aliases={}
    )
    predictions = {
        i: Prediction(question_id=i, retrieved=[], answer="Sim.", citations=[], latency_ms=int(i))
        for i in ids
    }
    cost = evaluate(dataset, predictions, ids=ids, other_ids=[])["cost"]
    assert (cost["latency_p50_ms"], cost["latency_p95_ms"]) == (50, 95)


def test_slices_by_number_of_laws_and_article_exclusions() -> None:
    report = score(BOTH)
    assert list(report["slices"]["laws"]) == ["several"]
    assert report["excluded_without_article_reference"] == 0
    both = evaluate(DATASET, PERFECT, ids=["001", "002"], other_ids=[])
    assert list(both["slices"]["laws"]) == ["none", "one"]
    assert both["excluded_without_article_reference"] == 1


def test_precision_and_recall_of_citations_keep_their_names() -> None:
    metrics = score(BOTH, cited=("Lei nº 1", "Lei nº 3", "Lei nº 4"))["per_question"][0]["metrics"]
    assert (metrics["doc_precision"], metrics["doc_citation_recall"]) == (0.3333333333333333, 0.5)


def test_law_date_is_not_a_wrong_value() -> None:
    answer = "R$ 100, conforme a Lei 9.250, de 26 de dezembro de 1995, em 30 dias"
    report = score(BOTH, answer, cited=("Lei nº 1", "Lei nº 2"))
    assert errors(report) == ["generation.missing_value"]


def test_dataset_titles_name_the_documents() -> None:
    titled = LAWS.model_copy(update={"titles": {"Lei do Imposto": "Lei nº 1"}})
    prediction = Prediction(
        question_id="001",
        retrieved=[],
        answer="x",
        citations=[Citation(doc_id="Lei do Imposto"), Citation(doc_id="Lei nº 2")],
    )
    report = evaluate(titled, {"001": prediction}, ids=["001"], other_ids=[])
    assert report["metrics"]["doc_f1"]["mean"] == 1


def test_a_system_without_article_labels_scores_zero_by_article() -> None:
    report = score([chunk("Lei nº 1"), chunk("Lei nº 2")])
    for name in ("recall@5", "hit@5", "precision@5", "ndcg@5", "mrr"):
        assert report["metrics"][f"article_{name}"] == {"mean": 0, "n": 1}
        assert report["metrics"][f"doc_{name}"] == {"mean": 1, "n": 1}
    assert report["funnel"]["article"] == {"passed": 0, "of": 1}
    assert "retrieval.article_missed" in errors(report)


def test_a_chunk_covering_several_articles_is_scored_on_all() -> None:
    dataset = Dataset(
        questions=[question("001", {"Lei nº 1"}, {("Lei nº 1", "8"), ("Lei nº 1", "9")}, "Sim.")],
        documents={"Lei nº 1": "x"},
        aliases={},
    )
    wide = Retrieved(doc_id="Lei nº 1", articles=["7 a 8", "9º"], score=1, in_context=True)
    prediction = Prediction(question_id="001", retrieved=[wide], answer="Sim.", citations=[])
    report = evaluate(dataset, {"001": prediction}, ids=["001"], other_ids=[])
    assert report["metrics"]["article_recall@5"]["mean"] == 1
    assert report["metrics"]["article_precision@5"]["mean"] == 1
    assert report["metrics"]["article_ndcg@5"]["mean"] == 1


def test_overlap_with_the_reference_is_reported_as_reference_only() -> None:
    report = evaluate(DATASET, PERFECT, ids=["001", "002"], other_ids=[])
    assert report["metrics"]["rouge_l"] == {"mean": 1, "n": 2}
    assert report["metrics"]["bleu"] == {"mean": 1, "n": 2}
    assert "rouge_l and bleu: word overlap, for reference only" in summary(report)


def test_each_ranking_metric_is_reported_under_its_own_name() -> None:
    metrics = score([chunk("Lei nº 3"), chunk("Lei nº 1", "8"), chunk("Lei nº 4")])["metrics"]
    means = {name: metrics[f"doc_{name}@5"]["mean"] for name in ("recall", "hit", "precision")}
    assert means == {"recall": 0.5, "hit": 1.0, "precision": 0.3333}
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert metrics["doc_ndcg@5"]["mean"] == round(expected, 4)


def test_report_and_summary_show_the_mean_number_of_articles_per_chunk() -> None:
    wide = Retrieved(doc_id="Lei nº 1", articles=["1 a 4", "2"], score=1, in_context=True)
    report = score([wide, chunk("Lei nº 2"), chunk("Lei nº 1", "8")])
    assert report["mean_articles_per_chunk"] == round(5 / 3, 4)  # (4 + 0 + 1) / 3
    assert "mean articles per retrieved chunk: 1.6667" in summary(report)


def test_no_chunks_means_no_mean_of_articles() -> None:
    report = evaluate(LAWS, {"001": NOTHING}, ids=["001"], other_ids=[], closed_book=True)
    assert report["mean_articles_per_chunk"] is None
    assert "articles per retrieved chunk" not in summary(report)


def test_document_metrics_do_not_depend_on_how_laws_are_cut_into_chunks() -> None:
    def scores(repeats: int) -> dict[str, float]:
        wrong = [Retrieved(doc_id="Lei nº 2", score=1, in_context=True)] * repeats
        right = Retrieved(doc_id="Lei nº 1", articles=["8"], score=1, in_context=True)
        answer = Prediction(question_id="001", retrieved=[*wrong, right], answer="", citations=[])
        report = evaluate(DATASET, {"001": answer}, ids=["001"], other_ids=[])
        metrics = report["per_question"][0]["metrics"]
        return {k: v for k, v in metrics.items() if k.startswith("doc_")}

    assert scores(1) == scores(7)
    assert scores(7)["doc_recall@5"] == 1.0


def test_report_and_summary_show_how_many_distinct_laws_were_retrieved() -> None:
    report = score([chunk("Lei nº 2"), chunk("Lei nº 2"), chunk("Lei nº 1", "8")])
    assert report["mean_laws_retrieved"] == 2.0
    assert "mean distinct laws retrieved: 2.0" in summary(report)


def test_an_ambiguous_name_is_not_a_law_outside_the_corpus() -> None:
    documents = {"Lei nº 1": "x", "IN SRF nº 84, de 1979": "a", "IN SRF nº 84, de 2001": "b"}
    dataset = DATASET.model_copy(update={"documents": documents})
    row = PERFECT["001"].model_copy(update={"citations": [Citation(doc_id="IN SRF nº 84")]})

    report = evaluate(dataset, {"001": row}, ids=["001"], other_ids=[])

    assert report["ambiguous_citations"] == 1
    assert "citation.outside_corpus" not in report["errors"]
    assert report["metrics"]["doc_f1"]["mean"] == 0


def test_stated_values_and_admitted_gaps_are_counted() -> None:
    row = PERFECT["001"].model_copy(
        update={"answer": "R$ 100,00 ou R$ 999,00.", "insufficient": True}
    )

    report = evaluate(DATASET, {"001": row}, ids=["001"], other_ids=[])

    assert report["values_stated"] == {"stated": 2, "in_gold": 1}
    assert report["insufficient_answers"] == 1
    assert "values stated that are in the gold answer: 1 of 2" in summary(report)
