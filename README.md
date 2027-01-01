<a href="https://giufalcao.vercel.app">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner-light.png" alt="Giulia Falcão, Senior Machine Learning Engineer" width="100%">
</picture>
</a>

# br-tax-rag

**English** · [Português](README.pt-BR.md)

**From a simple baseline to a measured system:** a RAG system that answers Brazilian personal income tax questions and cites the law, built on [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R), by Unicamp.

"Measured" means: an evaluation written before the system, a hypothesis committed before each change, a control, and a test split opened only for the baseline and the final system. **It is not a product and nothing here is tax advice.** It still gets many answers wrong. This is version 2. [Version 1](https://github.com/giufalcao/br-tax-rag/releases/tag/v1) is a frozen release. What is missing is in [Limits and next steps](#limits-and-next-steps).

Built by [Giulia Falcão](https://giufalcao.vercel.app), Senior ML Engineer.

## What I did, in short

- **Wrote the evaluation first.** Scores come from rules, so the same answers always give the same report.
- **Found that the public corpus was incomplete**, moved to a rebuilt one and measured again from zero.
- **Detected leaked answers.** Some rulings in the corpus quote the manual the questions come from. Those answers are out of the main score.
- **Located the limit before optimizing.** With the cited articles handed to the model, article citation F1 went from 0.37 to 0.58, so search was worth the work.
- **Rejected my own hypotheses** when the numbers didn't hold, and did not claim a gain the test couldn't show.
- **Kept cost and reproduction under control:** US$ 1.89 of API spend for the whole project, pinned data, and Docker images for the tests and the real system.

## Contents

1. [The problem](#the-problem)
2. [System design](#system-design)
3. [Evaluation](#evaluation)
4. [Results](#results)
5. [From baseline to current](#from-baseline-to-current)
6. [Exploratory corpus analysis](#exploratory-corpus-analysis)
7. [Decisions](#decisions)
8. [Limits and next steps](#limits-and-next-steps)
9. [How to run](#how-to-run)
10. [Data and license](#data-and-license)

## The problem

Given a taxpayer's question in everyday Portuguese, answer it and cite the law and the article behind the answer. A fluent answer isn't enough. It has to reach the right law, the right article and the right number. Get it wrong and the person deducts what they can't, or leaves money behind.

The dataset has 715 real questions, each with a reference answer and its legal sources, and 461 legal texts (453 in the rebuilt corpus of version 2). I split the questions into 501 for development and 214 for test.

Main metric: **article citation F1**, which balances citing every article that is needed against citing only what is needed. 1.0 is perfect. Scores come from rules, not from a model.

## System design

![Corpus, passages, hybrid search, reranking, answer, and how the answer is measured](assets/architecture.svg)

The constraints: one person, a laptop, a US$ 5 API budget, legal texts in Portuguese, and answers that have to point to an article.

There are two paths. **Indexing** runs once: download at a pinned revision, cut the documents, embed, save. **Answering** runs per question: search, rerank, fill a context of 2,478 tokens, call the model, parse the citations.

| Component | What I use | Why | What I didn't take, and why |
|---|---|---|---|
| Passages | one article each, with the law written on it | the answer has to cite an article | paragraphs and items as passages: same score, almost three times more of them |
| Embeddings | `BAAI/bge-m3`, local | multilingual, no cost per call, pinned revision | a hosted embedding: a bill for every experiment |
| Keyword search | BM25, fused by reciprocal rank | law numbers and legal terms are exact words | hybrid search without reranking: did not pass its rule |
| Vector store | a NumPy array, exact search | 20,816 passages take 85 MB | a vector database: nothing here needs one yet |
| Reranker | `BAAI/bge-reranker-v2-m3`, local | the right text was among the candidates, badly ordered | 50 candidates: slower, and no clear gain in what the model reads |
| Generator | `gpt-6-luna`, structured output | about US$ 0.0004 an answer | a larger model: not tested |
| Safety rails | spending cap, answer cache, test split behind a flag | a retry costs nothing twice, and the test isn't opened by accident | |

Indexing takes about 21 minutes on an Apple Silicon laptop. In version 1, search took 2.3 s per question and generation about 1.5 s.

**What this design doesn't have, and production would need:** a service in front of it, monitoring of what people ask, a way to update the corpus when a law changes, a check that refuses when the sources don't support an answer, and a person reviewing. I didn't build or measure any of it.

<details>
<summary>Modules</summary>

| Module in `src/br_tax_rag/` | Responsibility |
|---|---|
| `download.py`, `data.py`, `split.py` | fetch the dataset at a pinned revision, load it, split the questions |
| `chunking.py`, `articles.py` | passages and the articles each one holds |
| `embed.py`, `index.py`, `bm25.py`, `rerank.py`, `retrieve.py` | search |
| `generate.py`, `llm.py` | the answer, its cache and the spending cap |
| `metrics/`, `normalize.py`, `report.py`, `compare.py` | scores, and paired comparison of two runs |
| `errors.py`, `reading.py` | error taxonomy and error reading |
| `cli.py`, `predictions.py` | command line and the predictions contract |

</details>

## Evaluation

Any system writes one JSON line per question. The evaluation reads that file and the references. It calls no model, so the same file always gives the same report.

| Question | Metric |
|---|---|
| Did search find the right law and article? | recall, hit, precision and nDCG at 5, 10 and 20, and MRR |
| Did the answer cite it? | precision, recall and F1 |
| Are the amounts, percentages, dates and deadlines right? | share of reference values present |
| Where did a wrong answer go wrong? | first failing stage: retrieval, generation or citation |

<details>
<summary>How the scores are computed</summary>

The cut at 5, 10 or 20 counts distinct laws for law scores and retrieved passages for article scores, so the two are not comparable at the same k. A short result list can lower the law scores, and the report shows how many distinct laws came back. For nDCG, a passage takes one position for each reference law or article it brings for the first time, and 1.0 means all of them came first. The report also shows the mean number of articles per passage: check it before comparing systems that cut the laws differently.

</details>

### Leakage

The questions come from the tax authority's manual of questions and answers. The manual is not indexed, but some rulings quote it, and the manual itself copies laws. So the answer can be sitting in the corpus. Every reference answer is labelled by how much of it is copied:

1. **Detect.** Runs of 13 words equal to the corpus, the threshold of the [GPT-3 contamination analysis](https://arxiv.org/abs/2005.14165). An answer counts as copied when at least half of it is covered.
2. **Classify.** Copying a law or a legal act is what search should find. Copying the manual through a ruling is leakage.
3. **Read what the rules can't settle.** The verdicts are in [configs/leak_review_v2.json](configs/leak_review_v2.json). A model (Claude) read them from excerpts, not a person. They were read on the v2.0 corpus and checked against this one.
4. **Report both.** The main score leaves out leaked and unread copies. The full score stays next to it.

| Split | Clean | Copies a law | Copies a source act | Leaked |
|---|---|---|---|---|
| Development, 501 | 435 | 39 | 25 | 2 |
| Test, 214 | 189 | 15 | 10 | 0 |
| Version 2, development, 501 | 397 | 41 | 45 | 18 |
| Version 2, test, 214 | 174 | 16 | 16 | 8 |

In version 1 no test answer leaked, and the article scores on test are the same with the threshold at a quarter. The fuller corpus of version 2 holds more rulings that quote the manual, so 8 test answers leaked there. An answer reworded with other words is not caught. Each report records the hash of the predictions it scored, the labelling version and the hash of the verdicts.

Background: [Lewis et al.](https://arxiv.org/abs/2008.02637) on overlap between questions and training data, and [Kapoor and Narayanan](https://arxiv.org/abs/2207.07048) on leakage in machine learning research.

## Results

### Version 2: a fuller corpus and passages cut by article

Version 2 runs on a [rebuilt corpus](https://github.com/eduseiti/br-taxqa-r_v2.0) with corrected references, so **its numbers don't compare with version 1**. One question was tested: do passages cut at each article, with the law and article written on them, give better answers than fixed-size windows? Both systems use hybrid search with reranking and read the same amount of text (2,478 tokens). One article per passage reranks 30 candidates and fixed windows 20, because shorter passages need more to fill it. One test run, rule [written before it](experiments/07-test-v2.md), without leaked answers.

| Test split | Fixed windows | One article per passage | Change, 95% interval |
|---|---|---|---|
| **Article citation F1** | 0.38 | 0.42 | -0.004 to +0.081 |
| Law citation F1 | 0.53 | 0.55 | -0.020 to +0.067 |
| Article recall@5 | 0.37 | 0.38 | -0.033 to +0.053 |
| Reference values in the answer | 0.31 | 0.33 | -0.045 to +0.078 |

**The test does not show that cutting by article answers better.** The number went up, but the interval includes zero. In development the search had improved clearly (share of cited articles reaching the model: 0.31 to 0.36 with reranking), and the answers had not (F1 0.376 to 0.394).

### Version 1

| Version | What changed | Article recall@5, dev | Article F1, dev | Article F1, test | In the system |
|---|---|---|---|---|---|
| No search | the model answers from memory | | 0.255 | 0.25 | no |
| Baseline | embedding search over fixed-size passages | 0.373 | 0.343 | 0.34 | `--search dense --no-rerank` |
| + article cut | passages cut at article boundaries | 0.370 | not measured | not measured | **no**, rejected |
| + BM25 | keyword search added | 0.380 | not measured | not measured | **no**, rejected alone |
| **Current** | BM25 + reranking of 20 candidates | **0.410** | **0.371** | **0.40** | yes, default |

Recall@5 is the share of cited articles found in the 5 passages the model reads. All numbers here leave out the [leaked answers](#leakage): 2 in development, none in test.

On the test split, current over baseline, with 95% intervals (paired bootstrap): article F1 +0.067 (+0.021 to +0.117), law F1 +0.083 (+0.041 to +0.125) and article recall@5 +0.077 (+0.032 to +0.124).

![Test results by version](assets/results.svg)

**What didn't improve.** The model states 28% of the reference amounts, rates and dates, against 29% in the baseline and 38% without search.

## From baseline to current

Each step had its hypothesis and decision rule committed before the code.

| Step | Verdict | What it taught | Why it led to the next |
|---|---|---|---|
| [01 · Cut at articles](experiments/01-article-chunking.md) | rejected | cutting at the article, alone, did not help | the words of the question may matter: try keyword search |
| [02 · Hybrid search](experiments/02-hybrid-search.md) | rejected by the rule | recall@20 rose from 0.544 to 0.590, recall@5 barely moved | the right text was among the candidates, badly ordered |
| [03 · Reranking](experiments/03-reranking.md) | kept, narrowly | ordering was worth 0.03 in article recall@5 | is it still worth working on search? |
| [04 · Control](experiments/04-oracle-control.md) | search still matters | with the cited articles in hand, article F1 goes from 0.37 to 0.58 | yes. And the model and the references limit the rest |

The experiment files report all development questions. Leaving out the 2 leaked ones changes no verdict.

![Improvement loop: baseline, classify errors, read a sample, write a hypothesis, change one thing, keep or undo, repeat](assets/improvement-loop.svg)

## Exploratory corpus analysis

Before choosing how to index, I read and measure the documents. Each measurement has to change a decision. This is what version 2 started from.

### What I learned

| Question | What I found | What it changed |
|---|---|---|
| Is the corpus whole? | In the version 1 corpus the Civil Code was only its heading and the Constitution stopped at article 24. Some rulings were a different act with the same number | I moved to the rebuilt corpus and measured everything again |
| Is it the same problem after that? | Scores dropped. On the documents whose text stayed about the same, search gives the same result, so the corpus changed and the reading did not ([report](experiments/05-corpus-gap.json)) | The new corpus is a new baseline |
| What structure does it have? | 208 of 453 documents have articles, 15,813 in total | Cut at articles, and keep fixed windows for the rest |
| How big is an article? | Median 429 characters, 95% under 2,543, the largest 32,566 | Most fit in one passage. The long ones are split |
| How fine do the references point? | 36% point inside an article, to a paragraph or item | Test finer passages |
| Does text compete without helping? | The revoked 1999 tax regulation, almost a twin of the current one, is never cited and takes places in the ranking | A filter to test |
| Is the answer already in the corpus? | Yes. Some rulings quote the questions and answers manual itself | Copied answers are labelled and [left out of the main score](#leakage) |

### Hypotheses and verdicts

Development questions without copied answers, each rule written before measuring. Score: share of the cited articles that reach a context of 2,478 tokens, before reranking.

| Hypothesis | Score | Verdict |
|---|---|---|
| Control: fixed windows | 0.263 | |
| Naming the law on each passage helps | 0.248 | Rejected |
| One article per passage helps | 0.314 | Accepted |
| Adding paragraphs and items as passages helps more | 0.314 | Rejected: same score, almost three times the passages |

On the test split the accepted cut did not give clearly better answers. Still open: retrieving a small passage and handing the model the whole article, filtering revoked regulations, and measuring how many words questions and legal text share.

## Decisions

**For version 2, I would run one article per passage.** It found more of the cited articles in development, and nothing on test says it answers worse. I don't claim it answers better.

**In version 1 I would use the current system, and I would not let it answer a taxpayer alone.** It cites better than the baseline on questions it was not tuned on. At 0.40 article F1, a person still has to check the source.

### What each version delivers and what it costs

| | No search | Baseline | Current |
|---|---|---|---|
| Article F1, test | 0.25 | 0.34 | **0.40** |
| Search time per question | none | 0.7 s | 2.3 s |
| Local models | none | embeddings | embeddings and a 2.3 GB reranker |
| What to maintain | a prompt | an index | an index, keyword search and the reranker |

These are version 1 choices. Search times are medians of 20 development questions, uncached, on an Apple Silicon laptop. The answer itself costs about US$ 0.0004 per question.

| Scenario | Choice | Reason |
|---|---|---|
| A person reads the answer and checks the source | **Current** | better citations, and 2 s are acceptable |
| A search that must answer in under a second | **Baseline** | the reranker alone takes longer than that |

Reranking 20 candidates instead of 50 was chosen after looking at development results. In the first 5 and 10 passages there is no clear difference. At 20 passages, 50 candidates do better.

### Trade-offs

| Decision | Why | What I give up |
|---|---|---|
| Official scores come only from rules | The same file always gives the same report, at no cost | Rules can't tell if a free-text answer is complete |
| Split by question, not by linked group | Linked questions form one group of 226, larger than the whole test set | Some test questions have a linked one in development, so the report scores the two groups separately |
| Law scores count distinct laws | In a simulation, cutting laws into more passages changed the recall of the same ranking | Law and article scores aren't comparable at the same k |
| Norm dates don't count as answer values | "Lei 9.250, de 1995" was read as something the answer had to contain | It is a text pattern, and an unseen form can slip through |
| Test split used sparingly | In version 1, once for the baseline and once for the final system. In version 2, one run with both | Slower feedback on the number that counts |

### Targets

Written for the development split (501 questions) before the baseline, so I can't move them later. One of four is met: how high the first right law ranks (MRR).

| Metric | Target | Baseline | Current |
|---|---|---|---|
| Document recall@5 | 0.80 | 0.59 | 0.64 |
| Document recall@20 | 0.90 | 0.78 | 0.81 |
| Article recall@5 | 0.70 | 0.37 | 0.41 |
| Document MRR | 0.70 | 0.65 | **0.71** |

## Limits and next steps

**Limits of the system and of the evaluation**

- The test split has 214 questions. The intervals are about 0.04 wide on each side, so a smaller real gain can't be seen.
- In version 2 the two systems rerank 20 and 30 candidates, because one-article passages need more to fill the context. In development, 30 candidates did not help the fixed windows.

- In version 1, the dataset's copy of some norms is incomplete. The Civil Code is only its header, the Constitution stops at article 24, and a few entries are a website menu or an index instead of the norm. In development, 79 of the 90 cited law and article pairs that no passage carries come from this, so no search can reach them. Version 1 keeps the corpus as published, and version 2 uses the rebuilt one.
- Rules don't tell whether a free-text answer is complete or correct. An omitted exception with no number in it goes unnoticed.
- Some questions cite more than 5 laws, so a perfect system reaches 0.964 in document recall@5 on the development split.
- Norm dates are skipped by pattern. A form not seen in the data can be read as a value, and some numbered documents can lose a real date.
- Finding the reference values doesn't punish a wrong extra number. Read that score next to how many of the stated numbers are right.
- After the baseline ran on the test split, I fixed the article number recorded for one passage.
- The search covers only the documents the dataset cites, which is easier than searching all tax law.
- The model is called by name, not by a pinned version.
- Search precision counts only what came back, so returning few results isn't punished.
- A system that doesn't say which articles its passages hold scores zero on articles.
- Law references without the year can be ambiguous and stay unresolved.

**Future work**

| Idea | Why here | Source |
|---|---|---|
| Find the small passage and give the model the whole article | Cutting by article improved search more clearly than answers | [Prior et al.](https://arxiv.org/abs/2605.19806) |
| Filter revoked regulations before ranking | A revoked twin of the main regulation takes places in the ranking | Measured in development, not yet tested |
| Search with a hypothetical answer (HyDE) | People ask in everyday words, the law answers in its own | [Gao et al.](https://arxiv.org/abs/2212.10496) |
| Describe each passage with a model before indexing it | My one-line header did not help. A written context might | [Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) |
| A larger test set | Gains under 0.04 are invisible today | |
| Serve it: API, monitoring and corpus updates | Nothing here runs for a user yet | |
| Apply the same method to case law, then to multi-turn questions | To see if it holds outside income tax | [JurisTCU](https://arxiv.org/abs/2503.08379), [MTRAG](https://github.com/IBM/mt-rag-benchmark) |
| Score answers fact by fact | Rules can't tell if an answer is complete | |

Left out for now: agentic search ([it changes the architecture](https://recsys.substack.com/p/information-retrieval-in-2026-the) and adds cost to every question), training encoders ([Erbacher et al.](https://arxiv.org/abs/2612.31336)) and hosted decision models for reranking ([Liu et al.](https://arxiv.org/abs/2612.33328)).

## How to run

End to end with Docker, on invented data, with no network and no key:

```bash
docker compose run --rm demo
docker compose run --rm test
```

The real system, also in Docker. Docker on a Mac has no access to the GPU, so indexing there takes hours:

```bash
docker compose run --rm app download --dataset v2
docker compose run --rm app index --dataset v2 --chunking one-article --index data/index-v2-one-article
docker compose run --rm app retrieve --dataset v2 --index data/index-v2-one-article --candidates 30 --context-tokens 2478
docker compose run --rm app answer --dataset v2 --mode rag --index data/index-v2-one-article --candidates 30 --context-tokens 2478
```

The same commands run with [uv](https://docs.astral.sh/uv/), where indexing takes about 20 minutes on an Apple Silicon laptop:

```bash
uv sync --extra embed --extra api
uv run br-tax-rag download --dataset v2
uv run br-tax-rag index --dataset v2 --chunking one-article --index data/index-v2-one-article
uv run br-tax-rag estimate --dataset v2 --index data/index-v2-one-article   # cost before paying
uv run br-tax-rag answer --dataset v2 --mode rag --index data/index-v2-one-article --candidates 30 --context-tokens 2478
uv run br-tax-rag evaluate data/predictions-v2-rag-dev.jsonl --dataset v2
uv run br-tax-rag compare before.json after.json --without-leak
uv run pytest
```

Without `--dataset v2` the commands run version 1. `answer` needs `OPENAI_API_KEY` in the environment or in `.env`, and stops at a US$ 5 cap. The test split needs `--split test --milestone final`.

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

Version 2 uses the [v2.0 rebuild](https://github.com/eduseiti/br-taxqa-r_v2.0) by eduseiti (CC BY 4.0 as declared in the dataset, commit 9087e298); only its data is used, not its code. BR-TaxQA-R is by Unicamp's deep learning group, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded, not stored here. The code is [Apache 2.0](LICENSE).
