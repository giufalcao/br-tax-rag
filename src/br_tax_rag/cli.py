"""Command line: download, split, index, retrieve, evaluate."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from br_tax_rag.chunking import build_chunks, leaks
from br_tax_rag.data import DataFormatError, Dataset, load_dataset, load_split
from br_tax_rag.download import HashMismatch, download
from br_tax_rag.embed import BgeM3, MissingExtra, load_embedder
from br_tax_rag.index import Index, InvalidIndex
from br_tax_rag.predictions import InvalidPredictions, load_predictions
from br_tax_rag.report import MissingPredictions, evaluate, summary
from br_tax_rag.retrieve import retrieve
from br_tax_rag.split import make_split

SEED = 2024
EMBEDDERS = {"bge-m3": BgeM3.name, "fake": "fake"}


logger = logging.getLogger("br_tax_rag")

# Expected ways of stopping: bad download, unexpected data format, bad predictions, no index,
# no embedder libraries. Anything else is a bug and keeps its traceback.
STOPS = (
    OSError,
    HashMismatch,
    DataFormatError,
    InvalidIndex,
    InvalidPredictions,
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
    for name in ("download", "split", "index", "retrieve", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, default=Path("data/raw"))
        command.add_argument("--split-file", type=Path, default=Path("configs/split.json"))
        command.add_argument("--verbose", action="store_true", help="show the traceback")
        if name == "download":
            command.add_argument(
                "--include-optional", action="store_true", help="also fetch the CARF decisions"
            )
        if name in ("index", "retrieve"):
            command.add_argument("--index", type=Path, default=Path("data/index"))
        if name == "index":
            command.add_argument("--embedder", choices=EMBEDDERS, default="bge-m3")
        if name == "retrieve":
            command.add_argument("--out", type=Path, help="default: data/predictions-SPLIT.jsonl")
        if name == "evaluate":
            command.add_argument("predictions", type=Path)
        if name in ("retrieve", "evaluate"):
            command.add_argument("--split", choices=("dev", "test"), default="dev")
            command.add_argument(
                "--milestone",
                help="required to look at the test split",
                choices=("baseline", "final"),
            )
        if name == "evaluate":
            command.add_argument(
                "--closed-book",
                action="store_true",
                help="the system has no search: leave retrieval out of the report",
            )
            command.add_argument("--out", type=Path, default=Path("report.json"))
    return parser.parse_args(argv), parser


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.command == "download":
        print(download(Path("configs/data.json"), args.data, args.include_optional))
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
    if args.split == "test" and not args.milestone:
        parser.error("the test split needs --milestone (baseline or final)")
    dataset = load_dataset(args.data)
    split = load_split(args.split_file)
    if args.command == "retrieve":
        _retrieve(args, dataset, split[args.split])
        return
    predictions = load_predictions(args.predictions, {q.id for q in dataset.questions})
    other = "test" if args.split == "dev" else "dev"
    report = evaluate(
        dataset,
        predictions,
        ids=split[args.split],
        other_ids=split[other],
        closed_book=args.closed_book,
    )
    report = {"split": args.split, "milestone": args.milestone, **report}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(summary(report))


def _index(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    dataset = load_dataset(args.data)
    chunks = build_chunks(dataset.documents)
    leaked = leaks({q.id: q.answer for q in dataset.questions}, chunks)
    if leaked:
        logger.warning(
            "leakage: %d questions have their whole answer inside a chunk: %s",
            len({question for question, _ in leaked}),
            ", ".join(f"{question} in {doc_id}" for question, doc_id in leaked),
        )
    Index.build(chunks, load_embedder(EMBEDDERS[args.embedder])).save(args.index)
    print(
        f"{len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents, "
        f"{sum(not c.articles for c in chunks)} without article, "
        f"{time.perf_counter() - started:.1f} s"
    )


def _retrieve(args: argparse.Namespace, dataset: Dataset, ids: list[str]) -> None:
    index = Index.load(args.index)
    wanted = set(ids)
    questions = [q for q in dataset.questions if q.id in wanted]
    rows = retrieve(index, questions, load_embedder(index.embedder))
    out = args.out or Path(f"data/predictions-{args.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    print(f"{len(rows)} questions of the {args.split} split written to {out}")
