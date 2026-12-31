"""Command line: download, split, evaluate."""

import argparse
import json
import logging
import sys
from pathlib import Path

from br_tax_rag.data import DataFormatError, load_dataset, load_split
from br_tax_rag.download import HashMismatch, download
from br_tax_rag.predictions import InvalidPredictions, load_predictions
from br_tax_rag.report import MissingPredictions, evaluate, summary
from br_tax_rag.split import make_split

SEED = 2024


logger = logging.getLogger("br_tax_rag")

# Expected ways of stopping: bad download, unexpected data format, bad predictions.
# Anything else is a bug and keeps its traceback.
STOPS = (OSError, HashMismatch, DataFormatError, InvalidPredictions, MissingPredictions)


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
    for name in ("download", "split", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, default=Path("data/raw"))
        command.add_argument("--split-file", type=Path, default=Path("configs/split.json"))
        command.add_argument("--verbose", action="store_true", help="show the traceback")
        if name == "download":
            command.add_argument(
                "--include-optional", action="store_true", help="also fetch the CARF decisions"
            )
        if name == "evaluate":
            command.add_argument("predictions", type=Path)
            command.add_argument("--split", choices=("dev", "test"), default="dev")
            command.add_argument(
                "--milestone",
                help="required to look at the test split",
                choices=("baseline", "final"),
            )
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

    if args.split == "test" and not args.milestone:
        parser.error("the test split needs --milestone (baseline or final)")
    dataset = load_dataset(args.data)
    split = load_split(args.split_file)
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
