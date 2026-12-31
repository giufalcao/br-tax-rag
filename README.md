# br-tax-rag

Answers about Brazilian personal income tax, taken from the law and cited. I built the evaluation first. The system comes next.

**Status:** evaluation done, baseline in progress, **no results yet**. Nothing here is tax advice.

## Context

Brazilian income tax rules are spread over laws, decrees, normative instructions and rulings. [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R), by Unicamp, puts 715 real questions next to reference answers and the legal sources behind them.

## Problem

Someone asks if an expense is deductible. A fluent answer isn't enough. It has to reach the right law, the right article and the right number, and show where it came from. Get it wrong and the person deducts what they can't, or leaves money behind.

So the first question I had to answer was how I would know a change made the system better.

## Approach

1. Deterministic evaluation before any system. Done.
2. A simple baseline: fixed-size passages, local embeddings, one model answering with citations. In progress.
3. Classify the wrong answers with an error taxonomy, and read a sample by hand.
4. Write the hypothesis, change one thing, measure, then keep it or undo it, with the cost.

```mermaid
flowchart LR
    A[Simple baseline] --> B[Classify errors]
    B --> C[Read a sample by hand]
    C --> D[Write the hypothesis]
    D --> E[Change one thing]
    E --> F{Worth the cost?}
    F -- keep or undo --> B
```

## Decisions and trade-offs

| Decision | Why | What I give up |
|---|---|---|
| Official scores come only from rules | The same file always gives the same report, at no cost | Rules can't tell if a free-text answer is complete. An LLM judge may come later, as support |
| Split by question, not by linked group | Linked questions form one group of 226, larger than the whole test set | Some test questions have a linked one in development, so I report both scores separately |
| Law scores count distinct laws | In a simulation, cutting laws into more passages changed the recall of the same ranking | Law and article scores aren't comparable at the same k |
| Norm dates are not answer values | "Lei 9.250, de 1995" was being read as something the answer had to contain | It is a text pattern, and a form I haven't seen can slip through |
| Test split used twice | Once for the baseline, once for the final system | Slower feedback on the number that counts |

The corpus also had 17 documents twice, under different names. They count as one.

## Results

None yet. The baseline fills this section. These targets for the development split were written before it, so I can't move them later.

| Metric | Target | Result |
|---|---|---|
| Document recall@5 | 0.80 | pending |
| Document recall@20 | 0.90 | pending |
| Article recall@5 | 0.70 | pending |
| Document MRR | 0.70 | pending |

## Evaluation

Any system writes one JSON line per question. The evaluation reads that file and the gold references. It calls no model, so the same file always gives the same report.

| Question | Metric |
|---|---|
| Did search find the right law and article? | recall, hit, precision and nDCG at 5, 10 and 20, and MRR |
| Did the answer cite it? | precision, recall and F1 |
| Are the amounts, percentages, dates and deadlines right? | share of gold values present |
| Where did a wrong answer go wrong? | first failing stage: retrieval, generation or citation |

The report also has a per-question funnel, slices (one law or several, with or without values, linked or independent questions), cost and latency. `rouge_l` and `bleu` are there for reference only.

### How the scores are computed

The cut at 5, 10 or 20 counts distinct laws for law scores and retrieved passages for article scores, so the two are not comparable at the same k. A short result list can lower the law scores, and the report shows how many distinct laws came back. For nDCG, a passage takes one position for each gold law or article it brings for the first time, and 1.0 means all of them came first. The report also shows the mean number of articles per passage: check it before comparing systems that cut the laws differently.

## How to run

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

### Predictions file

One JSON object per line, shown here on several lines:

```json
{"question_id": "001",
 "retrieved": [{"doc_id": "Lei nº 9.250", "articles": ["8", "9"], "score": 0.9, "in_context": true}],
 "answer": "...",
 "citations": [{"doc_id": "Lei nº 9.250", "article": "8"}],
 "input_tokens": 0, "output_tokens": 0, "cost_usd": 0, "latency_ms": 0}
```

`retrieved` is in rank order.

## Limits

- Rules don't tell whether a free-text answer is complete or correct. An omitted exception with no number in it goes unnoticed.
- Some questions have more than 5 gold laws, so a perfect system reaches 0.964 in document recall@5 on the development split.
- Norm dates are skipped by pattern. A form not seen in the data can be read as a value, and some numbered documents can lose a real date.
- precision@k divides by what was returned, so returning fewer than k is not penalised.
- A system that doesn't label passages with articles scores zero by article.
- Law references without the year can be ambiguous and stay unresolved.

## Data and license

BR-TaxQA-R is by Unicamp's deep learning group, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded, not stored here. The code is [Apache 2.0](LICENSE).
