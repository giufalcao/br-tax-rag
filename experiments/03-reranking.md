# 03. Rerank the candidates with a cross-encoder

Written before the code.

## Problem

The right article is often among the candidates and not in the first 5: article recall@20 is 0.54 and recall@5 is 0.37. Hybrid search raised recall@20 to 0.59 (experiment 02).

## Change

`BAAI/bge-reranker-v2-m3` reads the question with each of the first 50 passages and reorders those 50. The rest keep their order. It runs locally.

Two arms, each compared with the current default (embeddings only):

- **A:** rerank the embedding candidates. One change.
- **B:** rerank the hybrid candidates. Two changes, because 02 did not pass on its own.

## Hypothesis

Article recall@5 goes from 0.37 to at least 0.45.

## Decision rule

An arm passes if, question by question on the development split:

- the 95% bootstrap interval of the change in article recall@5 is above zero, and
- document recall@5 drops by no more than 0.02.

If both pass, keep B only if it beats A with an interval above zero. Otherwise keep A, which is simpler.

## Trade-off to report

Added while the run was going, before any result. It does not change the decision rule.

- Gain: the change in article recall@5.
- Latency: search time per question, without cached scores, on the same machine for each arm.
- Cost: API cost per question, and what has to be downloaded and run.

## Extra look at depth

Added while the run was going, before any result. Exploratory: it does not change the decision rule.

- Rerank only the first 20 candidates instead of 50, from the cached scores.
- Report article recall@5 and the time each depth would take.

## Result

Development split. **Arm A fails. Arm B passes** and is kept. The hypothesis (0.45) was not met.

| Metric | Baseline | A: dense + rerank | B: hybrid + rerank |
|---|---|---|---|
| Article recall@5 | 0.371 | 0.397 (-0.002 to +0.055) | **0.405** (+0.003 to +0.064) |
| Article recall@20 | 0.544 | 0.596 | 0.631 |
| Document recall@5 | 0.589 | 0.619 | 0.636 |
| Document MRR | 0.646 | 0.707 | 0.707 |

Brackets are the 95% interval of the change. B passes narrowly on the metric the rule uses, two arms were tried, and B changes two things at once. B does not beat A clearly on article recall@5 (-0.009 to +0.024). That clause applies only when both pass.

### Latency and cost

Median of 20 development questions, uncached, on an Apple Silicon laptop.

| Step | Seconds per question |
|---|---|
| Embedding search | 0.67 |
| Hybrid search | 0.69 |
| Reranking 20 candidates | 2.33 |
| Reranking 50 candidates | 5.87 |

No API cost. It needs a 2.3 GB model run locally.

### Depth 20 (exploratory)

Arms A and B reordered 50 candidates; the code now reorders 20.

Hybrid with 20 candidates: article recall@5 0.411 (+0.009 to +0.072 against the baseline), document recall@5 0.637, document MRR 0.711. Against 50 candidates there is no clear difference in article recall@5 or recall@10, which covers what the model reads. Deeper in the list 20 is worse: article recall@20 drops from 0.631 to 0.590 (-0.064 to -0.019). It takes 2.5 times less reranking time. This was not part of the decision rule, so it is a choice made after looking at development results.

### Answers with the new search

Measured after the search decision, on the 501 development questions, against the baseline answers. This run uses 20 candidates and one corrected article label.

| Metric | Baseline | New search | Change, 95% interval |
|---|---|---|---|
| Article citation F1 | 0.342 | 0.371 | +0.001 to +0.057 |
| Law citation F1 | 0.449 | 0.507 | +0.031 to +0.086 |
| Gold values in the answer | 0.292 | 0.344 | -0.001 to +0.105 |

Citations improve, by article only just. No clear change in values. The answers cost US$ 0.19.

### Test split, once, with the system frozen

214 questions, against the baseline on the same split. The baseline was labelled before the one-article fix.

| Metric | Baseline | Current | Change, 95% interval |
|---|---|---|---|
| Article recall@5 | 0.370 | 0.447 | +0.032 to +0.124 |
| Article citation F1 | 0.336 | 0.404 | +0.021 to +0.117 |
| Law citation F1 | 0.445 | 0.528 | +0.041 to +0.125 |
| Document recall@5 | 0.612 | 0.655 | +0.006 to +0.081 |
| Gold values in the answer | 0.292 | 0.280 | -0.097 to +0.068 |

