"""Command line: download, split, index, retrieve, estimate, answer, evaluate, paraphrase."""

import argparse
import json
import logging
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from br_tax_rag.bm25 import Bm25
from br_tax_rag.chunking import (
    CHUNKINGS,
    Article,
    Chunk,
    build_chunks,
    build_located_chunks,
    headings,
    leaks,
)
from br_tax_rag.compare import compare
from br_tax_rag.copied import LABEL_VERSION, label_answers, load_review, quoting_documents
from br_tax_rag.data import DataFormatError, Dataset, Question, load_dataset, load_split
from br_tax_rag.data_v2 import load_v2
from br_tax_rag.download import HashMismatch, download
from br_tax_rag.embed import BgeM3, FakeEmbedder, MissingExtra, load_embedder
from br_tax_rag.generate import build_request, predict
from br_tax_rag.index import Index, InvalidIndex
from br_tax_rag.llm import (
    CAP_USD,
    MINI,
    MODEL,
    READER_MODEL,
    Budget,
    CachedLlm,
    FakeLlm,
    Llm,
    LlmError,
    OpenAILlm,
    Request,
    Usage,
    cost_usd,
    read_spent,
    worst_case_usd,
)
from br_tax_rag.paraphrase import find_paraphrases
from br_tax_rag.predictions import (
    InvalidPredictions,
    Prediction,
    Retrieved,
    load_predictions,
)
from br_tax_rag.provenance import (
    code_version,
    file_sha256,
    read_sidecar,
    sha256,
    write_sidecar,
)
from br_tax_rag.reading import (
    Case,
    ab_sheet,
    label_request,
    parse_label,
    pick,
    pick_pairs,
    sheet,
)
from br_tax_rag.report import MissingPredictions, evaluate, summary
from br_tax_rag.rerank import CANDIDATES, BgeReranker, CachedReranker, FakeReranker, Reranker
from br_tax_rag.retrieve import IN_CONTEXT, oracle_context, retrieve, search
from br_tax_rag.split import make_split

SEED = 2024
LEAK_REVIEW = Path("configs/leak_review_v2.json")
EMBEDDERS = {"bge-m3": BgeM3.name, "fake": "fake"}
MODELS: dict[str, Callable[[], Llm]] = {MODEL: OpenAILlm, "fake": FakeLlm}
MODES = ("closed-book", "rag", "oracle")
CACHE = Path("data/llm-cache")
# Each dataset has its own files, so that a run on one never overwrites the other.
MANIFESTS = {"v1": Path("configs/data.json"), "v2": Path("configs/data_v2.json")}
DATA = {"v1": Path("data/raw"), "v2": Path("data/v2")}
INDEXES = {"v1": Path("data/index"), "v2": Path("data/index-v2")}
# Invented spending of the fake model never counts against the real cap.
LEDGERS = {MODEL: Path("data/spend.json"), "fake": Path("data/spend-fake.json")}
# Guesses for the estimate, used until a reply was measured.
_TOKENS_PER_CHARACTER = 1 / 3.5
_OUTPUT_TOKENS = 1000


logger = logging.getLogger("br_tax_rag")

# Expected ways of stopping: bad download, unexpected data format, bad predictions, no index,
# no embedder libraries. Anything else is a bug and keeps its traceback.
STOPS = (
    OSError,
    HashMismatch,
    DataFormatError,
    InvalidIndex,
    InvalidPredictions,
    LlmError,
    MissingExtra,
    MissingPredictions,
)


def main(argv: list[str] | None = None) -> None:
    args, parser = _parse(argv)
    logging.basicConfig(
        format="%(message)s",
        level=logging.DEBUG if args.verbose else logging.WARNING,
        stream=sys.stderr,
        force=True,
    )
    try:
        _run(args, parser)
    except STOPS as error:
        first_line = str(error).splitlines()[0] if str(error) else ""
        logger.error("error: %s: %s", type(error).__name__, first_line)
        logger.debug("traceback", exc_info=True)
        sys.exit(1)


def _parse(argv: list[str] | None) -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(prog="br-tax-rag")
    commands = parser.add_subparsers(dest="command", required=True)
    comparing = commands.add_parser("compare", help="two reports, question by question")
    comparing.add_argument("before", type=Path)
    comparing.add_argument("after", type=Path)
    comparing.add_argument(
        "--without-leak", action="store_true", help="only questions with no leaked answer"
    )
    comparing.add_argument("--verbose", action="store_true", help="show the traceback")
    counting = commands.add_parser(
        "context-tokens", help=f"median tokens of the first {IN_CONTEXT} chunks"
    )
    counting.add_argument("predictions", type=Path)
    counting.add_argument("--verbose", action="store_true", help="show the traceback")
    rewritten = commands.add_parser(
        "paraphrase", help="clean answers close to a chunk, to read by hand"
    )
    rewritten.add_argument("--dataset", choices=("v2",), default="v2")
    rewritten.add_argument("--data", type=Path, help="default: data/v2")
    rewritten.add_argument("--index", type=Path, help="default: data/index-v2")
    rewritten.add_argument("--out", type=Path, required=True)
    rewritten.add_argument("--leak-review", type=Path, default=LEAK_REVIEW)
    rewritten.add_argument("--verbose", action="store_true", help="show the traceback")
    for name in (
        "download",
        "split",
        "index",
        "retrieve",
        "estimate",
        "answer",
        "evaluate",
        "read-errors",
        "compare-readers",
    ):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, help="default: data/raw, or data/v2")
        if name != "compare-readers":
            command.add_argument("--dataset", choices=MANIFESTS, default="v1")
        command.add_argument("--split-file", type=Path, default=Path("configs/split.json"))
        command.add_argument("--verbose", action="store_true", help="show the traceback")
        if name == "download":
            command.add_argument(
                "--include-optional", action="store_true", help="also fetch the CARF decisions"
            )
        if name in ("index", "retrieve", "estimate", "answer", "read-errors", "compare-readers"):
            command.add_argument("--index", type=Path, help="default: data/index, or data/index-v2")
        if name in ("retrieve", "estimate", "answer"):
            command.add_argument("--search", choices=("dense", "hybrid"), default="hybrid")
            command.add_argument(
                "--rerank",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="reorder the first candidates",
            )
            command.add_argument(
                "--context-tokens",
                type=int,
                help="the model reads the chunks that fit, instead of the first 5",
            )
            command.add_argument("--candidates", type=int, default=CANDIDATES)
        if name == "index":
            command.add_argument("--embedder", choices=EMBEDDERS, default="bge-m3")
            command.add_argument("--chunking", choices=CHUNKINGS, default="fixed")
        if name == "retrieve":
            command.add_argument(
                "--exclude-quoting",
                action="store_true",
                help="rank as if the documents that quote the manual were not indexed",
            )
            command.add_argument("--out", type=Path, help="default: data/predictions-SPLIT.jsonl")
            command.add_argument(
                "--depth",
                type=int,
                default=0,
                help="keep at least this many chunks of each question",
            )
        if name in ("evaluate", "read-errors", "compare-readers"):
            command.add_argument("predictions", type=Path)
        if name == "compare-readers":
            command.add_argument("labels", type=Path, nargs=2, help="NAME-labels.jsonl files")
        if name == "read-errors":
            command.add_argument("report", type=Path, help="the report of those predictions")
        if name in ("estimate", "answer"):
            command.add_argument("--model", choices=MODELS, default=MODEL)
            command.add_argument("--mode", choices=MODES, required=name == "answer")
        if name == "answer":
            command.add_argument("--limit", type=int, help="only the first N questions")
            command.add_argument(
                "--out", type=Path, help="default: data/predictions-MODE-SPLIT.jsonl"
            )
        if name in ("retrieve", "estimate", "answer", "evaluate"):
            command.add_argument("--split", choices=("dev", "test"), default="dev")
            command.add_argument(
                "--milestone",
                help="required to look at the test split",
                choices=("baseline", "final"),
            )
        if name == "evaluate":
            command.add_argument(
                "--leak-review",
                type=Path,
                default=LEAK_REVIEW,
                help="verdicts on the copied answers; the question ids are the same in v1 and v2",
            )
            command.add_argument(
                "--closed-book",
                action="store_true",
                help="the system has no search: leave retrieval out of the report",
            )
            command.add_argument("--out", type=Path, help="default: report.json")
            command.add_argument(
                "--budget", type=int, help="also article recall within this many tokens"
            )
    args = parser.parse_args(argv)
    dataset = getattr(args, "dataset", "v1")
    if getattr(args, "data", None) is None:
        args.data = DATA[dataset]
    if getattr(args, "index", None) is None:
        args.index = INDEXES[dataset]
    if args.command == "index" and dataset == "v1" and args.chunking not in ("fixed", "article"):
        parser.error(f"--chunking {args.chunking} needs --dataset v2")
    return args, parser


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.command == "compare":
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in (args.before, args.after)]
        print("| metric | before | after | change, 95% interval | better | worse | n |")
        print("|---" * 7 + "|")
        for name, d in compare(reports[0], reports[1], without_leak=args.without_leak).items():
            print(
                f"| {name} | {d.before:.4f} | {d.after:.4f} | {d.low:+.4f} to {d.high:+.4f} "
                f"| {d.better} | {d.worse} | {d.n} |"
            )
        return
    if args.command == "context-tokens":
        _context_tokens(args)
        return
    if args.command == "download":
        print(download(MANIFESTS[args.dataset], args.data, args.include_optional))
        return
    if args.command == "split":
        if args.split_file.exists():
            parser.error(f"{args.split_file} exists; the split is frozen")
        split = make_split(load_dataset(args.data).questions, seed=SEED)
        args.split_file.write_text(json.dumps({"seed": SEED, **split}) + "\n")
        print({name: len(split[name]) for name in ("dev", "test")})
        return

    if args.command == "index":
        _index(args)
        return
    if args.command == "paraphrase":
        _paraphrase(args)
        return
    if getattr(args, "split", "dev") == "test" and not args.milestone:
        parser.error("the test split needs --milestone (baseline or final)")
    if getattr(args, "mode", None) == "oracle" and args.split == "test":
        parser.error("the oracle control reads the reference answers' articles: dev split only")
    dataset, _ = _load(args)
    split = load_split(args.split_file)
    if args.command == "retrieve":
        _retrieve(args, dataset, split[args.split])
        return
    if args.command == "estimate":
        _estimate(args, dataset, split[args.split])
        return
    if args.command == "answer":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be at least 1")
        _answer(args, dataset, split[args.split])
        return
    if args.command == "compare-readers":
        _compare_readers(args, dataset, split["dev"])
        return
    if args.command == "read-errors":
        _read_errors(args, dataset, split["dev"])
        return
    predictions = load_predictions(args.predictions, {q.id for q in dataset.questions})
    other = "test" if args.split == "dev" else "dev"
    # Without verdicts, every doubtful copy is unreviewed and counts as leaked. v2 requires them.
    reviewed = args.dataset == "v2" or args.leak_review.exists()
    review = load_review(args.leak_review) if reviewed else {}
    report = evaluate(
        dataset,
        predictions,
        ids=split[args.split],
        other_ids=split[other],
        closed_book=args.closed_book,
        budget=args.budget,
        copy=label_answers(dataset, review),
        copy_25=label_answers(dataset, review, threshold=0.25),
    )
    produced = {
        "produced_by": {
            "predictions_sha256": file_sha256(args.predictions),
            "label_version": LABEL_VERSION,
            "leak_review_sha256": file_sha256(args.leak_review) if reviewed else None,
            "run": read_sidecar(args.predictions),
        }
    }
    report = {"split": args.split, "milestone": args.milestone, **produced, **report}
    out = args.out or Path("report.json" if args.dataset == "v1" else "report-v2.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(summary(report))


def _read_errors(args: argparse.Namespace, dataset: Dataset, ids: list[str]) -> None:
    """Fifty wrong answers of the development split, and a sheet with twenty to label blind."""
    for name in ("openai", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    rows = json.loads(args.report.read_text(encoding="utf-8"))["per_question"]
    fifty, twenty = pick([row for row in rows if row["id"] in set(ids)])
    cases = _cases(args, dataset, fifty)
    out = Path("data/reading" if args.dataset == "v1" else "data/reading-v2")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheet.html").write_text(sheet([cases[i] for i in twenty]), encoding="utf-8")
    budget = Budget(LEDGERS[MODEL])
    cache = CachedLlm(OpenAILlm(READER_MODEL, MINI), CACHE, budget)
    labels, failed = [], 0
    try:
        for question_id in fifty:
            reply, _ = cache.ask(label_request(cases[question_id]))
            label = parse_label(reply)
            failed += label is None
            if label:
                labels.append({"id": question_id, "category": label[0], "reason": label[1]})
            text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labels)
            (out / "model-labels.jsonl").write_text(text, encoding="utf-8")
    finally:
        budget.close()
    # The categories are not printed: the person labels without having seen them.
    print(f"{len(labels)} labelled, {failed} failed, {len(twenty)} cases in {out / 'sheet.html'}")
    print(f"spent so far US$ {budget.spent:.4f} of {CAP_USD:g}")


def _laws_read(retrieved: list[Retrieved]) -> list[str]:
    return [r.doc_id for r in retrieved if r.in_context]


def _cases(args: argparse.Namespace, dataset: Dataset, ids: list[str]) -> dict[str, Case]:
    """What the system was shown and what it answered, for each question."""
    predictions = load_predictions(args.predictions, {q.id for q in dataset.questions})
    cases = {}
    for question, read, request in _requests(args, dataset, "rag", _questions(dataset, ids)):
        row = predictions[question.id]
        if _laws_read(read) != _laws_read(row.retrieved):
            raise SystemExit(
                f"question {question.id}: {args.predictions} was not answered with the context "
                "rebuilt here (dense search, no reranking). Only the baseline can be read."
            )
        cases[question.id] = Case(
            question=question,
            shown=request.input,
            answer=row.answer,
            citations=[f"{c.doc_id}, art. {c.article or '-'}" for c in row.citations],
        )
    return cases


def _compare_readers(args: argparse.Namespace, dataset: Dataset, ids: list[str]) -> None:
    readers = {}
    for path in args.labels:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        readers[path.name.removesuffix("-labels.jsonl")] = {
            r["id"]: (r["category"], r["reason"]) for r in rows if r["id"] in set(ids)
        }
    first, second = readers.values()
    chosen = pick_pairs(first, second)
    cases = _cases(args, dataset, chosen)
    page, key = ab_sheet([cases[i] for i in chosen], readers)
    out = Path("data/reading")
    (out / "ab-sheet.html").write_text(page, encoding="utf-8")
    (out / "ab-key.json").write_text(json.dumps(key) + "\n", encoding="utf-8")
    print(f"{len(chosen)} cases in {out / 'ab-sheet.html'}")


def _load(args: argparse.Namespace) -> tuple[Dataset, dict[str, list[Article]]]:
    """The dataset and, for v2 only, where the articles are."""
    if getattr(args, "dataset", "v1") == "v2":
        return load_v2(args.data)
    return load_dataset(args.data), {}


def _context_tokens(args: argparse.Namespace) -> None:
    text = args.predictions.read_text(encoding="utf-8")
    ids = {json.loads(line)["question_id"] for line in text.split("\n") if line.strip()}
    rows = load_predictions(args.predictions, ids).values()
    first = [[r.tokens for r in row.retrieved[:IN_CONTEXT]] for row in rows]
    sizes = [size for row in first for size in row if size is not None]
    if not sizes or len(sizes) != sum(map(len, first)):
        raise InvalidPredictions("no token counts: retrieve from an index of v2")
    sums = [sum(size or 0 for size in row) for row in first]
    print(
        f"first {IN_CONTEXT} chunks, median of the sum per question: {statistics.median(sums):g}; "
        f"median of one chunk: {statistics.median(sizes):g}; {len(first)} questions"
    )


def _index(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    dataset, articles = _load(args)
    if args.dataset == "v2":
        chunks = build_located_chunks(dataset.documents, articles, args.chunking)
    else:
        chunks = build_chunks(dataset.documents, by_article=args.chunking == "article")
    leaked = leaks({q.id: q.answer for q in dataset.questions}, chunks)
    if leaked:
        logger.warning(
            "leakage: %d questions have their whole answer inside a chunk: %s",
            len({question for question, _ in leaked}),
            ", ".join(f"{question} in {doc_id}" for question, doc_id in leaked),
        )
    embedder = load_embedder(EMBEDDERS[args.embedder])
    if args.dataset == "v2":
        counts = embedder.count([chunk.text for chunk in chunks])
        chunks = [
            chunk.model_copy(update={"tokens": count})
            for chunk, count in zip(chunks, counts, strict=True)
        ]
    chunking = args.chunking if args.dataset == "v2" else None
    Index.build(chunks, embedder, chunking).save(args.index)
    print(
        f"{len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents, "
        f"{sum(not c.articles for c in chunks)} without article, "
        f"{time.perf_counter() - started:.1f} s"
    )


def _paraphrase(args: argparse.Namespace) -> None:
    dataset, _ = _load(args)
    labels = label_answers(dataset, load_review(args.leak_review))
    index = Index.load(args.index)
    answers = {q.id: q.answer for q in dataset.questions}
    found = find_paraphrases(answers, labels, index, load_embedder(index.embedder))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(found, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"{len(found['candidates'])} clean answers at or above {found['threshold']:.4f}, "
        f"the median of {found['known_copies']} known copies, written to {args.out}"
    )


def _keywords(args: argparse.Namespace, index: Index) -> Bm25 | None:
    # Reading the errors has no such option: it must rebuild what the baseline saw.
    if getattr(args, "search", "dense") != "hybrid":
        return None
    return Bm25([chunk.text for chunk in index.chunks])


def _reranker(args: argparse.Namespace, index: Index) -> Reranker | None:
    if not getattr(args, "rerank", False):
        return None
    if index.embedder == FakeEmbedder.name:  # invented data: no model to download
        return FakeReranker()
    return CachedReranker(BgeReranker(), Path("data/rerank-scores.json"))


def _provenance(
    args: argparse.Namespace, index: Index | None, reranker: Reranker | None, depth: int = 0
) -> dict[str, Any]:
    """index is None when nothing is searched."""
    tokens = getattr(args, "context_tokens", None)
    manifest = file_sha256(MANIFESTS[args.dataset])
    found = (
        None
        if index is None
        else {
            "chunking": index.chunking,
            "embedder": index.embedder,
            "chunks": len(index.chunks),
            "chunks_sha256": index.sha256,
        }
    )
    search = (
        None
        if index is None
        else {
            "search": args.search,
            "rerank": reranker.name if reranker else None,
            "candidates": args.candidates,
            "depth": depth,
            **({} if tokens is None else {"context_tokens": tokens}),
            "exclude_quoting": getattr(args, "exclude_quoting", False),
        }
    )
    return {
        "command": args.command,
        "code": code_version(),
        "dataset": {"id": args.dataset, "manifest_sha256": manifest},
        "split": args.split,
        "index": found,
        "search": search,
    }


def _retrieve(args: argparse.Namespace, dataset: Dataset, ids: list[str]) -> None:
    index = Index.load(args.index)
    wanted = set(ids)
    questions = [q for q in dataset.questions if q.id in wanted]
    reranker = _reranker(args, index)
    produced = _provenance(args, index, reranker, args.depth)  # of the index as it is on disk
    if args.exclude_quoting:
        index = index.without(quoting_documents(dataset.documents))
    rows = retrieve(
        index,
        questions,
        load_embedder(index.embedder),
        _keywords(args, index),
        reranker,
        args.depth,
        args.candidates,
        args.context_tokens,
    )
    name = "predictions" if args.dataset == "v1" else "predictions-v2"
    out = args.out or Path(f"data/{name}-{args.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    write_sidecar(out, produced)
    print(f"{len(rows)} questions of the {args.split} split written to {out}")


def _requests(
    args: argparse.Namespace,
    dataset: Dataset,
    mode: str,
    questions: list[Question],
    index: Index | None = None,
    reranker: Reranker | None = None,
) -> list[tuple[Question, list[Retrieved], Request]]:
    if mode == "closed-book":
        return [(q, [], build_request(q, None)) for q in questions]
    if index is None:
        index = Index.load(args.index)
        reranker = _reranker(args, index)
    found = search(
        index,
        questions,
        load_embedder(index.embedder),
        _keywords(args, index),
        reranker,
        candidates=getattr(args, "candidates", CANDIDATES),
        context_tokens=getattr(args, "context_tokens", None),
    )
    if mode == "oracle":
        rows = zip(questions, found, strict=True)
        located = {doc_id: headings(a) for doc_id, a in _load(args)[1].items()}
        requests = [
            _oracle(q, index, dataset.documents, context, located) for q, (_, context) in rows
        ]
        untouched = sum(
            bool(q.gold_articles) and not any(r.doc_id in q.gold_docs for r in read)
            for q, read, _ in requests
        )
        logger.warning("oracle: %d questions have no cited document in what it reads", untouched)
        return requests
    return [
        (q, row.retrieved, build_request(q, context))
        for q, (row, context) in zip(questions, found, strict=True)
    ]


def _oracle(
    question: Question,
    index: Index,
    documents: dict[str, str],
    searched: list[Chunk],
    located: dict[str, list[tuple[int, str | None]]],
) -> tuple[Question, list[Retrieved], Request]:
    context = oracle_context(question, index.chunks, documents, searched, located=located)
    read = [
        Retrieved(doc_id=c.doc_id, articles=c.articles, score=1.0, in_context=True) for c in context
    ]
    return question, read, build_request(question, context)


def _questions(dataset: Dataset, ids: list[str]) -> list[Question]:
    wanted = set(ids)
    return sorted((q for q in dataset.questions if q.id in wanted), key=lambda q: q.id)


def _estimate(args: argparse.Namespace, dataset: Dataset, ids: list[str]) -> None:
    """What answering would cost. It calls no model and spends nothing."""
    cache = CachedLlm(MODELS[args.model](), CACHE, budget=None)
    questions = _questions(dataset, ids)
    lines = ["| mode | calls | cached | expected US$ | worst case US$ |", "|---" * 5 + "|"]
    notes = []
    total = 0.0
    allowed = [m for m in MODES if m != "oracle" or args.split != "test"]
    for mode in [args.mode] if args.mode else allowed:
        requests = [request for _, _, request in _requests(args, dataset, mode, questions)]
        seen = [(r, reply) for r in requests if (reply := cache.peek(r))]
        missing = [r for r in requests if not cache.peek(r)]
        per_character, output = _TOKENS_PER_CHARACTER, _OUTPUT_TOKENS
        if seen:
            characters = sum(len(r.instructions + r.input) for r, _ in seen)
            per_character = sum(reply.usage.input_tokens for _, reply in seen) / characters
            output = round(sum(reply.usage.output_tokens for _, reply in seen) / len(seen))
            notes.append(f"{mode}: measured on {len(seen)} reply(ies), {output} output tokens each")
        else:
            notes.append(
                f"{mode}: not measured yet, assuming {output} output tokens and "
                f"{1 / per_character:g} characters per token"
            )
        expected = sum(
            cost_usd(
                Usage(
                    input_tokens=round(len(r.instructions + r.input) * per_character),
                    output_tokens=output,
                )
            )
            for r in missing
        )
        total += expected
        worst = sum(worst_case_usd(r) for r in missing)
        lines.append(f"| {mode} | {len(requests)} | {len(seen)} | {expected:.4f} | {worst:.4f} |")
    print(
        "\n".join(
            [
                f"model {args.model}, {args.split} split",
                *lines,
                *notes,
                f"expected US$ {total:.4f}; "
                f"spent so far US$ {read_spent(LEDGERS[args.model]):.4f}, cap US$ {CAP_USD:g}",
            ]
        )
    )


def _answer(args: argparse.Namespace, dataset: Dataset, ids: list[str]) -> None:
    # The libraries of the API log requests when the root logger is verbose.
    for name in ("openai", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    questions = _questions(dataset, ids)[: args.limit]
    index = None if args.mode == "closed-book" else Index.load(args.index)
    reranker = None if index is None else _reranker(args, index)
    requests = _requests(args, dataset, args.mode, questions, index, reranker)
    name = "predictions" if args.dataset == "v1" else "predictions-v2"
    out = args.out or Path(f"data/{name}-{args.mode}-{args.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    prompts = "".join(request.model_dump_json() for _, _, request in requests)
    model = {
        "name": args.model,
        "mode": args.mode,
        "limit": args.limit,
        "prompt_sha256": sha256(prompts.encode()),
    }
    write_sidecar(out, {**_provenance(args, index, reranker), "model": model})
    budget = Budget(LEDGERS[args.model])
    llm: Llm = MODELS[args.model]()
    cache = CachedLlm(llm, CACHE, budget)
    rows: list[Prediction] = []
    failures: Counter[str] = Counter()
    hits = 0
    try:
        # One row at a time: what was paid for is on disk even if the run stops.
        with out.open("w", encoding="utf-8") as handle:
            for question, retrieved, request in requests:
                reply, cached = cache.ask(request)
                row, failure = predict(question, retrieved, reply)
                handle.write(row.model_dump_json() + "\n")
                handle.flush()
                rows.append(row)
                hits += cached
                if failure:
                    failures[failure] += 1
                    logger.warning("question %s: %s reply, left empty", question.id, failure)
    finally:
        budget.close()
        _print_spending(args, out, rows, hits, failures, budget.spent)


def _print_spending(
    args: argparse.Namespace,
    out: Path,
    rows: list[Prediction],
    hits: int,
    failures: Counter[str],
    spent: float,
) -> None:
    total = sum(r.cost_usd for r in rows)
    failed = ", ".join(f"{kind} {n}" for kind, n in sorted(failures.items())) or "none"
    print(
        f"{len(rows)} answers ({args.mode}, {args.split}) written to {out}: "
        f"{len(rows) - hits} calls, {hits} from cache\n"
        f"tokens: input {sum(r.input_tokens for r in rows)}, "
        f"output {sum(r.output_tokens for r in rows)} "
        f"(reasoning {sum(r.reasoning_tokens for r in rows)})\n"
        f"cost of these answers US$ {total:.6f}, mean US$ {total / max(len(rows), 1):.6f}; "
        f"spent so far US$ {spent:.6f} of {CAP_USD:g}\n"
        f"failed: {failed}"
    )
