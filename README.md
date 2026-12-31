# br-tax-rag

A retrieval-augmented system for questions about Brazilian personal income tax, built evaluation first. The data is [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R): 715 questions with reference answers and the legal sources behind them.

**There is no RAG system yet, and no results.** What exists is the deterministic evaluation that every version of the system will be measured with. Nothing here is tax advice.

## What the evaluation measures

Any system writes one JSON line per question (retrieved passages, answer, citations, tokens, cost, latency). The evaluation reads that file and the gold references. It calls no model, so the same file always gives the same report.

| Question | Metric |
|---|---|
| Did search find the right law and article? | recall@5, @10, @20 and MRR |
| Did the answer cite it? | precision, recall and F1 |
| Are the amounts, percentages, dates and deadlines right? | share of gold values present |
| Where did a wrong answer go wrong? | first failing stage: retrieval, generation or citation |

The report also has a per-question funnel, slices (one law or several, with or without values, linked to the other split or independent), cost and latency.

## How to run

With [uv](https://docs.astral.sh/uv/), from the project root:

```bash
uv run br-tax-rag download
uv run br-tax-rag evaluate predictions.jsonl --split dev
uv run br-tax-rag evaluate predictions.jsonl --split dev --closed-book
uv run pytest
```

`download` fetches the files at a pinned revision and checks their hashes. Tests use invented data and need no network.

Use `--closed-book` only for a system without search. It leaves the search metrics out, and it rejects predictions that have retrieved passages. Without it, a run that retrieves nothing scores zero on them. The report says which mode it ran in.

## Decisions

- **The split is frozen** in `configs/split.json`: 501 development and 214 test questions, stratified by having a legal reference. Linked questions form a group of 226, too large to keep on one side, so the report scores linked and independent ones separately.
- **The test split is for two moments**, the baseline and the final system. The command asks for `--milestone`.
- **17 documents appear twice** in the corpus under different names and count as one.

## Limits

- Rules do not tell whether a free-text answer is complete or correct. An omitted exception with no number in it goes unnoticed.
- Some questions have more than 5 gold documents, so a perfect system reaches 0.964 in document recall@5 on the development split.
- If the retrieved passages carry no article labels, search by article is not scored.
- Law dates are skipped by pattern. A form not seen in the data may still be read as a value.
- Law references written without the year can be ambiguous and stay unresolved.

More limits, and the plan, are in [docs/design/fase1-plano.md](docs/design/fase1-plano.md) (in Portuguese).

## Next

1. An LLM judge as support, calibrated against human labels.
2. A closed-book run and a first RAG, then one improvement at a time.

## Data

BR-TaxQA-R, by Unicamp's deep learning group, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is downloaded, not stored in this repository.

## License

The code is licensed under [Apache 2.0](LICENSE). The data keeps its own license.
