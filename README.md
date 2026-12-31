# br-tax-rag

Answering questions about Brazilian personal income tax from the law itself, with sources. A wrong answer here has a cost: someone deducts what they can't, or leaves money behind.

I built the evaluation before the system. Most RAG projects start with a demo and look for a metric later. This one started by defining what "better" means, so every change can be measured the same way, and reverted when it doesn't pay off.

The data is [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R): 715 questions with reference answers and the legal sources behind them.

## Where it stands

| Step | State |
|---|---|
| Deterministic evaluation | done |
| Baseline: simple search, then answers with citations | in progress |
| Improvements, one at a time | not started |
| LLM judge, calibrated against human labels | later, if rules miss too much |

There are no results yet. Nothing here is tax advice.

## What I fixed before any model ran

- **The obvious split was broken.** Keeping linked questions on the same side creates one group of 226, larger than the whole test set. I split by question instead and report linked and independent scores separately.
- **Chunk size could change the score.** In a simulation, the same ranking got a different law recall depending on how many passages each law was cut into. Law scores now count distinct laws, as long as search returns enough of them.
- **A law's date is not an answer.** "Lei 9.250, de 1995" was being read as a value the answer had to contain. Norm names are now separated from real dates and deadlines.
- **The corpus repeats itself.** 17 documents appear twice under different names. They count as one.

## How the system will grow

```mermaid
flowchart LR
    A[Simple baseline] --> B[Classify errors]
    B --> C[Read a sample by hand]
    C --> D[Write the hypothesis]
    D --> E[Change one thing]
    E --> F{Worth the cost?}
    F -- keep or undo --> B
```

Search is measured before paying for any answer. The test split is used twice: once for the baseline and once for the final system.

Targets for the development split, written before the baseline so I can't move them later:

| Metric | Target |
|---|---|
| Document recall@5 | 0.80 |
| Document recall@20 | 0.90 |
| Article recall@5 | 0.70 |
| Document MRR | 0.70 |

## What gets measured

Any system writes one JSON line per question. The evaluation reads that file and the gold references. It calls no model, so the same file always gives the same report.

| Question | Metric |
|---|---|
| Did search find the right law and article? | recall, hit, precision and nDCG at 5, 10 and 20, and MRR |
| Did the answer cite it? | precision, recall and F1 |
| Are the amounts, percentages, dates and deadlines right? | share of gold values present |
| Where did a wrong answer go wrong? | first failing stage: retrieval, generation or citation |

The report also has a per-question funnel, slices (one law or several, with or without values, linked or independent questions), cost and latency. `rouge_l` and `bleu` are there for reference only.

## Run it

End to end with Docker, on invented data, with no network and no key:

```bash
docker compose run --rm demo
docker compose run --rm test
```

On the real data, with [uv](https://docs.astral.sh/uv/):

```bash
uv run br-tax-rag download
uv run br-tax-rag evaluate predictions.jsonl --split dev
uv run pytest
```

`download` fetches the files at a pinned revision and checks their hashes. Add `--closed-book` to `evaluate` for a system without search.

## Predictions file

One JSON object per line, shown here on several lines:

```json
{"question_id": "001",
 "retrieved": [{"doc_id": "Lei nº 9.250", "articles": ["8", "9"], "score": 0.9, "in_context": true}],
 "answer": "...",
 "citations": [{"doc_id": "Lei nº 9.250", "article": "8"}],
 "input_tokens": 0, "output_tokens": 0, "cost_usd": 0, "latency_ms": 0}
```

`retrieved` is in rank order.

## How the scores are computed

The cut at 5, 10 or 20 counts distinct laws for law scores and retrieved passages for article scores, so the two are not comparable at the same k. A short result list can lower the law scores, and the report shows how many distinct laws came back. For nDCG, a passage takes one position for each gold law or article it brings for the first time, and 1.0 means all of them came first. The report also shows the mean number of articles per passage: check it before comparing systems that cut the laws differently.

## Limits

- Rules don't tell whether a free-text answer is complete or correct. An omitted exception with no number in it goes unnoticed.
- Some questions have more than 5 gold laws, so a perfect system reaches 0.964 in document recall@5 on the development split.
- Norm dates are skipped by pattern. A form not seen in the data can be read as a value, and some numbered documents can lose a real date.
- precision@k divides by what was returned, so returning fewer than k is not penalised.
- A system that doesn't label passages with articles scores zero by article.
- Law references without the year can be ambiguous and stay unresolved.

## Data and license

BR-TaxQA-R is by Unicamp's deep learning group, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded, not stored here. The code is [Apache 2.0](LICENSE).
