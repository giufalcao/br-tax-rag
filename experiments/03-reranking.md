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

Pending.
