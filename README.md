# br-tax-rag

A retrieval-augmented system for questions about Brazilian personal income tax, built evaluation first. The data is [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R): 715 questions with reference answers and the legal sources behind them.

I built the evaluation before the system, so every change can be measured the same way. Nothing here is tax advice.

## Status

| Step | State |
|---|---|
| Deterministic evaluation | done |
| Baseline: simple search, then answers with citations | in progress |
| Improvements, one at a time | not started |
| LLM judge, calibrated against human labels | later, if rules miss too much |

**There are no results yet.** This section changes when the baseline is measured.

## How the system will grow

1. Start simple: fixed-size passages, local embeddings, one model answering with citations.
2. Measure search before paying for any answer.
3. Measure the baseline on the test split once.
4. Classify the wrong answers with an error taxonomy and read a sample by hand.
5. Write down the hypothesis, change one thing, measure, keep it or undo it, with the cost.

Targets for the development split, written before the baseline: document recall@5 of 0.80, document recall@20 of 0.90, article recall@5 of 0.70 and document MRR of 0.70.

## What the evaluation measures

Any system writes one JSON line per question (retrieved passages, answer, citations, tokens, cost, latency). The evaluation reads that file and the gold references. It calls no model, so the same file always gives the same report.

| Question | Metric |
|---|---|
| Did search find the right law and article? | recall, hit, precision and nDCG at 5, 10 and 20, and MRR |
| Did the answer cite it? | precision, recall and F1 |
| Are the amounts, percentages, dates and deadlines right? | share of gold values present |
| Where did a wrong answer go wrong? | first failing stage: retrieval, generation or citation |

The cut at 5, 10 or 20 differs by level. **By article** it counts retrieved passages: recall@k is what the first k cover, and precision@k is the share of them with a gold article. **By law** it counts distinct laws, in the order they first appear, and precision@k is the share of those laws that are gold. With a list long enough to reach k distinct laws, the size of the passages does not change the law scores. With a short list it does, so the report shows the mean number of distinct laws retrieved. The two levels are not comparable at the same k.

For nDCG, a passage takes one position for each gold law or article it brings for the first time, and one position if it brings none. The ideal holds every gold item, so 1.0 means all of them came first. The order of the list inside a passage changes nothing. The report shows the mean number of articles per retrieved passage: read it before comparing systems that split the laws differently.

The report also shows `rouge_l` and `bleu`, the word overlap with the reference answer. They are there for reference only and are not a quality score.

The report also has a per-question funnel, slices (one law or several, with or without values, linked to the other split or independent), cost and latency.

## Predictions file

One JSON object per line:

```json
{"question_id": "001",
 "retrieved": [{"doc_id": "Lei nº 9.250", "articles": ["8", "9"], "score": 0.9, "in_context": true}],
 "answer": "...",
 "citations": [{"doc_id": "Lei nº 9.250", "article": "8"}],
 "input_tokens": 0, "output_tokens": 0, "cost_usd": 0, "latency_ms": 0}
```

(shown on several lines to be readable). `retrieved` is in rank order. Each passage has a list, `articles`, because a passage may cover several. It replaced the single `article` field, which is now rejected. An empty or missing list means no label, and that passage scores nothing by article. A citation has one `article`.

## Run it end to end with Docker

```bash
docker compose run --rm demo
docker compose run --rm test
```

`demo` runs the real command on invented data: it downloads from local files, splits, and evaluates predictions with some right and some wrong answers, then prints the report. `test` runs the whole test suite. The containers have no network. The image holds only code, tests and the demo, never the dataset or any key. After a change in the code, add `--build`.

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
- Some questions have more than 5 gold documents, so with one law per passage a perfect system reaches 0.964 in document recall@5 on the development split.
- A date that follows "nº X, de" is read as the name of a norm and not as a value. Receipts, invoices, processes, instalments, contracts, cheques and similar are exceptions when the noun is at most two words before the number. Anything else numbered can still lose its date.
- precision@k divides by the passages returned, so returning fewer than k is not penalised.
- A system that does not label its passages with articles scores zero by article.
- Law dates are skipped by pattern. A form not seen in the data may still be read as a value.
- Law references written without the year can be ambiguous and stay unresolved.

More limits, and the plan, are in [docs/design/fase1-plano.md](docs/design/fase1-plano.md) (in Portuguese).

## Data

BR-TaxQA-R, by Unicamp's deep learning group, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is downloaded, not stored in this repository.

## License

The code is licensed under [Apache 2.0](LICENSE). The data keeps its own license.
