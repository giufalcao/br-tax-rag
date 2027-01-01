# br-tax-rag

Answers about Brazilian personal income tax, taken from the law and cited. I built the evaluation first, then the simplest system it could measure, then changed one thing at a time.

Nothing here is tax advice.

## Results

214 test questions, same model and same instructions. Scores come from rules, not from a model.

| Score | No search | First search | Current |
|---|---|---|---|
| Cited the right law (F1) | 0.34 | 0.45 | **0.53** |
| Cited the right article (F1) | 0.25 | 0.34 | **0.40** |
| Right article in the 5 passages the model reads (recall) | | 0.37 | **0.45** |
| Gold amounts, rates and dates in the answer | **38%** | 29% | 28% |
| Answers saying the information is not enough | 5 | 54 | 34 |

"Current" is keyword plus embedding search, reordered by a local cross-encoder. Against the first search, article F1 gains 0.07 (95% interval 0.02 to 0.12). Reranking adds about 2 seconds per question on a laptop and no API cost. Answering the 214 questions cost US$ 0.08.

Two things did not improve. The model still states fewer of the required numbers than it does without search. And by recall, more than half of the cited articles are still missing from what it reads.

**Where the limit is.** I handed the model the cited articles directly, on the development split, as a control. Article F1 went from 0.37 to 0.58. Search is still the main limit, and it isn't the only one: with the right text in front of it, the model gets to 0.58.

## The problem

Brazilian income tax rules are spread over laws, decrees, normative instructions and rulings. [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R), by Unicamp, puts 715 real questions next to reference answers and the legal sources behind them.

Someone asks if an expense is deductible. A fluent answer isn't enough. It has to reach the right law, the right article and the right number, and show where it came from. So the first question I had to answer was how I would know a change made the system better.

## Approach

1. Deterministic evaluation before any system.
2. A simple baseline: fixed-size passages, local embeddings (`BAAI/bge-m3`), `gpt-6-luna` answering with citations.
3. Classify the wrong answers with an error taxonomy.
4. Write the hypothesis and the decision rule, change one thing, measure, keep or undo.

![Improvement loop: baseline, classify errors, read a sample, write a hypothesis, change one thing, keep or undo, repeat](assets/improvement-loop.svg)

## Experiments

Each one starts with a hypothesis and a decision rule, committed before the code.

| # | Change | Result |
|---|---|---|
| [01](experiments/01-article-chunking.md) | Cut passages at article boundaries | Rejected: article recall@5 went from 0.371 to 0.368 |
| [02](experiments/02-hybrid-search.md) | Add keyword search (BM25) to the embeddings | Rejected by the rule: article recall@5 0.371 to 0.380. Recall@20 did improve, 0.544 to 0.590 |
| [03](experiments/03-reranking.md) | Rerank the candidates with a local cross-encoder, over hybrid search | Kept, narrowly: article recall@5 0.371 to 0.405, about 6 s more per question. With 20 candidates instead of 50, 0.411 and about 2 s |
| [04](experiments/04-oracle-control.md) | Control: give the model the cited articles | Article F1 0.37 to 0.58, so search is still worth working on |

## Decisions and trade-offs

| Decision | Why | What I give up |
|---|---|---|
| Official scores come only from rules | The same file always gives the same report, at no cost | Rules can't tell if a free-text answer is complete. An LLM judge may come later, as support |
| Split by question, not by linked group | Linked questions form one group of 226, larger than the whole test set | Some test questions have a linked one in development, so I report both scores separately |
| Law scores count distinct laws | In a simulation, cutting laws into more passages changed the recall of the same ranking | Law and article scores aren't comparable at the same k |
| Norm dates are not answer values | "Lei 9.250, de 1995" was being read as something the answer had to contain | It is a text pattern, and a form I haven't seen can slip through |
| Test split used twice | Once for the baseline, once for this system | Slower feedback on the number that counts |

## Targets

Written for the development split (501 questions) before the baseline, so I can't move them later. One of four is met.

| Metric | Target | Baseline | Current |
|---|---|---|---|
| Document recall@5 | 0.80 | 0.59 | 0.64 |
| Document recall@20 | 0.90 | 0.78 | 0.81 |
| Article recall@5 | 0.70 | 0.37 | 0.41 |
| Document MRR | 0.70 | 0.65 | **0.71** |

## Next

| Idea | Why here | Source |
|---|---|---|
| Cut passages along the structure of the law, and write the law and article on each one | Today a passage is searched without knowing which law it came from | [Prior et al.](https://arxiv.org/abs/2605.19806), [Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) |
| Run this system on the rebuilt v2.0 of the dataset | It has the full text of norms that are incomplete here | [eduseiti/br-taxqa-r_v2.0](https://github.com/eduseiti/br-taxqa-r_v2.0) |
| Search with a hypothetical answer (HyDE) | People ask in everyday words, the law answers in its own | [Gao et al.](https://arxiv.org/abs/2212.10496) |
| Score answers fact by fact | Rules can't tell if an answer is complete | |

Left out for now: agentic search ([it changes the architecture](https://recsys.substack.com/p/information-retrieval-in-2026-the) and adds cost to every question), training encoders ([Erbacher et al.](https://arxiv.org/abs/2612.31336)) and hosted decision models for reranking ([Liu et al.](https://arxiv.org/abs/2612.33328)).

## Evaluation

Any system writes one JSON line per question. The evaluation reads that file and the gold references. It calls no model, so the same file always gives the same report.

| Question | Metric |
|---|---|
| Did search find the right law and article? | recall, hit, precision and nDCG at 5, 10 and 20, and MRR |
| Did the answer cite it? | precision, recall and F1 |
| Are the amounts, percentages, dates and deadlines right? | share of gold values present |
| Where did a wrong answer go wrong? | first failing stage: retrieval, generation or citation |

The report also has a per-question funnel, slices (one law or several, with or without values, linked or independent questions), cost and latency. `rouge_l` and `bleu` are there for reference only.

<details>
<summary>How the scores are computed</summary>

The cut at 5, 10 or 20 counts distinct laws for law scores and retrieved passages for article scores, so the two are not comparable at the same k. A short result list can lower the law scores, and the report shows how many distinct laws came back. For nDCG, a passage takes one position for each gold law or article it brings for the first time, and 1.0 means all of them came first. The report also shows the mean number of articles per passage: check it before comparing systems that cut the laws differently.

</details>

## How to run

End to end with Docker, on invented data, with no network and no key:

```bash
docker compose run --rm demo
docker compose run --rm test
```

On the real data, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra embed --extra api
uv run br-tax-rag download
uv run br-tax-rag index                      # local embeddings, about 30 minutes on a Mac
uv run br-tax-rag retrieve --split dev       # search only, no cost: hybrid, then reranking
uv run br-tax-rag retrieve --split dev --search dense --no-rerank   # the baseline search
uv run br-tax-rag estimate --split dev       # cost before paying
uv run br-tax-rag answer --mode rag --split dev
uv run br-tax-rag evaluate data/predictions-rag-dev.jsonl --split dev
uv run br-tax-rag compare before.json after.json   # two reports, question by question
uv run pytest
```

The first search was measured with `--search dense --no-rerank`; add it to `retrieve` and `answer` to reproduce them. `download` fetches the files at a pinned revision and checks their hashes. `answer` needs `OPENAI_API_KEY` in the environment or in `.env`, and stops at a US$ 5 cap. Use `--mode closed-book` for the run without search, and add `--closed-book` when you evaluate it.

<details>
<summary>Predictions file</summary>

One JSON object per line, shown here on several lines:

```json
{"question_id": "001",
 "retrieved": [{"doc_id": "Lei nº 9.250", "articles": ["8", "9"], "score": 0.9, "in_context": true}],
 "answer": "...",
 "citations": [{"doc_id": "Lei nº 9.250", "article": "8"}], "insufficient": false,
 "input_tokens": 0, "output_tokens": 0, "cost_usd": 0, "latency_ms": 0}
```

`retrieved` is in rank order.

</details>

## Limits

- The dataset's copy of some norms is incomplete. The Civil Code is only its header, the Constitution stops at article 24, and a few entries are a website menu or an index instead of the norm. In development, 79 of the 90 cited law and article pairs that no passage carries come from this, so no search can reach them. I keep the corpus as published.
- Rules don't tell whether a free-text answer is complete or correct. An omitted exception with no number in it goes unnoticed.
- Some questions have more than 5 gold laws, so a perfect system reaches 0.964 in document recall@5 on the development split.
- Norm dates are skipped by pattern. A form not seen in the data can be read as a value, and some numbered documents can lose a real date.
- The share of gold values doesn't punish a wrong guess. Read it next to how many stated values are gold.
- The first search on the test split was labelled before a fix that changed one article label in one passage.
- The search covers only the documents the dataset cites, which is easier than searching all tax law.
- The model is called by name, not by a pinned version.
- precision@k divides by what was returned, so returning fewer than k is not penalised.
- A system that doesn't label passages with articles scores zero by article.
- Law references without the year can be ambiguous and stay unresolved.

## Data and license

BR-TaxQA-R is by Unicamp's deep learning group, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded, not stored here. The code is [Apache 2.0](LICENSE).
