# br-tax-rag

**A RAG system that answers Brazilian income tax questions and cites the law.** Article citation went from 0.34 to 0.40 F1, and law citation from 0.45 to 0.53, on questions held out for the test.

I'm [Giulia Falcão](https://giufalcao.vercel.app), a Senior ML Engineer based in Recife, Brazil, working remotely. I built the evaluation first, then the simplest system it could measure, then changed one thing at a time.

Nothing here is tax advice.

## Contents

- [The problem](#the-problem)
- [Results](#results)
- [How I worked](#how-i-worked)
- [Experiments](#experiments)
- [Decisions and trade-offs](#decisions-and-trade-offs)
- [Targets](#targets)
- [Limits](#limits)
- [Next](#next)
- [Evaluation](#evaluation)
- [How to run](#how-to-run)
- [Data and license](#data-and-license)

## The problem

Someone asks if an expense is deductible. A fluent answer isn't enough: it has to reach the right law, the right article and the right number, and show where each came from. Get it wrong and the person deducts what they can't, or leaves money behind.

The rules are spread over laws, decrees, normative instructions and rulings. [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R), by Unicamp, puts 715 real questions next to reference answers and their legal sources.

## Results

214 test questions, same model and same instructions. Scores come from rules, not from a model. F1 balances citing everything that is needed against citing only what is needed, and 1.0 is perfect.

| Score | No search | Baseline | Current |
|---|---|---|---|
| Cited the right law (F1) | 0.34 | 0.45 | **0.53** |
| Cited the right article (F1) | 0.25 | 0.34 | **0.40** |
| Share of the right articles in the 5 passages the model reads | | 0.37 | **0.45** |
| Share of the reference amounts, rates and dates in the answer | **0.38** | 0.29 | 0.28 |
| Answers saying the information is not enough (of 214) | 5 | 54 | 34 |

- **Baseline:** embedding search over fixed-size passages.
- **Current:** keyword plus embedding search, reordered by a local cross-encoder.

**What improved.** Article F1 gained 0.07 over the baseline (95% interval 0.02 to 0.12). Reranking adds about 2 seconds per question on a laptop and no API cost. Answering the 214 questions cost US$ 0.08.

**What didn't.** The model states fewer of the required numbers than it does without search. And more than half of the cited articles still don't reach it.

**Where the limit is.** As a control, I handed the model the cited articles directly, on the development split. Article F1 went from 0.37 to 0.58. Search is still the main limit, but not the only one: with the right text in front of it, the model stops at 0.58.

## How I worked

1. Deterministic evaluation before any system.
2. A simple baseline: fixed-size passages, local embeddings (`BAAI/bge-m3`), `gpt-6-luna` answering with citations.
3. Sort the wrong answers with an error taxonomy.
4. Write the hypothesis and the decision rule, change one thing, measure, keep or undo.

![Improvement loop: baseline, classify errors, read a sample, write a hypothesis, change one thing, keep or undo, repeat](assets/improvement-loop.svg)

## Experiments

Each hypothesis and decision rule was committed before the code. Numbers are from the development split. Recall@5 is the share of cited articles found in the first 5 passages.

| # | Change | Verdict | What happened |
|---|---|---|---|
| [01](experiments/01-article-chunking.md) | Cut passages at article boundaries | Rejected | Article recall@5 0.371 to 0.368 |
| [02](experiments/02-hybrid-search.md) | Add keyword search (BM25) to the embeddings | Rejected | Article recall@5 0.371 to 0.380, not a clear gain |
| [03](experiments/03-reranking.md) | Rerank hybrid results with a local cross-encoder | Kept, narrowly | Article recall@5 0.371 to 0.405. Reranking 20 candidates instead of 50 takes 2 s instead of 6 |
| [04](experiments/04-oracle-control.md) | Control: give the model the cited articles | Search still matters | Article F1 0.37 to 0.58 |

## Decisions and trade-offs

| Decision | Why | What I give up |
|---|---|---|
| Official scores come only from rules | The same file always gives the same report, at no cost | Rules can't tell if a free-text answer is complete |
| Split by question, not by linked group | Linked questions form one group of 226, larger than the whole test set | Some test questions have a linked one in development, so both scores are reported |
| Law scores count distinct laws | In a simulation, cutting laws into more passages changed the recall of the same ranking | Law and article scores aren't comparable at the same k |
| Norm dates don't count as answer values | "Lei 9.250, de 1995" was read as something the answer had to contain | It is a text pattern, and an unseen form can slip through |
| Test split used twice | Once for the baseline, once for the current system | Slower feedback on the number that counts |

## Targets

Written for the development split (501 questions) before the baseline, so I can't move them later. One of four is met: how high the first right law ranks (MRR).

| Metric | Target | Baseline | Current |
|---|---|---|---|
| Document recall@5 | 0.80 | 0.59 | 0.64 |
| Document recall@20 | 0.90 | 0.78 | 0.81 |
| Article recall@5 | 0.70 | 0.37 | 0.41 |
| Document MRR | 0.70 | 0.65 | **0.71** |

## Limits

- The dataset's copy of some norms is incomplete. The Civil Code is only its header, the Constitution stops at article 24, and a few entries are a website menu or an index instead of the norm. In development, 79 of the 90 cited law and article pairs that no passage carries come from this, so no search can reach them. I keep the corpus as published.
- Rules don't tell whether a free-text answer is complete or correct. An omitted exception with no number in it goes unnoticed.
- Some questions have more than 5 gold laws, so a perfect system reaches 0.964 in document recall@5 on the development split.
- Norm dates are skipped by pattern. A form not seen in the data can be read as a value, and some numbered documents can lose a real date.
- The share of gold values doesn't punish a wrong guess. Read it next to how many stated values are gold.
- The baseline on the test split was labelled before a fix that changed one article label in one passage.
- The search covers only the documents the dataset cites, which is easier than searching all tax law.
- The model is called by name, not by a pinned version.
- precision@k divides by what was returned, so returning fewer than k is not penalised.
- A system that doesn't label passages with articles scores zero by article.
- Law references without the year can be ambiguous and stay unresolved.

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

The baseline was measured with `--search dense --no-rerank`; add it to `retrieve` and `answer` to reproduce them. `download` fetches the files at a pinned revision and checks their hashes. `answer` needs `OPENAI_API_KEY` in the environment or in `.env`, and stops at a US$ 5 cap. Use `--mode closed-book` for the run without search, and add `--closed-book` when you evaluate it.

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

## Data and license

BR-TaxQA-R is by Unicamp's deep learning group, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded, not stored here. The code is [Apache 2.0](LICENSE).
