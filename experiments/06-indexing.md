# 06. How to cut and address the passages

Written before measuring any arm. Corpus: v2.0.

## Problem

Fixed windows start and end in the middle of articles, and a passage from the middle of a law does not say which law it is.

## Arms

| Arm | `--chunking` | Passages |
|---|---|---|
| 0 | `fixed` | 2,000 characters, 200 overlap (the current one) |
| 1 | `fixed-header` | The same, each starting with its address |
| 2 | `one-article` | One article each; long ones cut into paragraphs and items; address header |
| 3 | `multi` | Arm 2, plus each paragraph and item on its own |

## Hypotheses

1. The address header helps (arm 1 above arm 0).
2. Cutting by article helps more (arm 2 above arm 1).
3. Finer units on top help most (arm 3 above arm 2).

## Measure

Article recall within a token budget, on the development split, hybrid search without reranker, 100 passages kept. Passages are taken in rank order while they fit. The budget is what the first 5 passages of arm 0 take (median per question), fixed before arms 1 to 3 are retrieved. Also reported: document recall, index size and indexing time.

## Decision rule

An arm passes if the 95% bootstrap interval of its change against arm 0, in article recall within the budget, is entirely above zero. Among arms that pass, the highest wins; if the interval between two of them includes zero, the one with fewer passages wins. If none passes, fixed windows stay.

The two best arms then go through the reranker, with enough candidates to fill the budget.

## Amendment, before any arm was measured

Copied answers (see configs/leak_review_v2.json): the decision rule is applied to the questions without leak. All questions are reported beside them, and the clean set is also shown with the copy threshold at 25%.

## Result

Development questions without leak (377), hybrid search without reranker, 2,478 tokens.

| Arm | Passages | Article recall in budget | Change against arm 0, 95% | Document recall@5 |
|---|---|---|---|---|
| 0 fixed | 9,869 | 0.263 | | 0.554 |
| 1 fixed-header | 9,869 | 0.248 | -0.037 to +0.007 | 0.549 |
| 2 one-article | 20,816 | 0.314 | +0.022 to +0.081 | 0.574 |
| 3 multi | 58,762 | 0.314 | +0.021 to +0.083 | 0.587 |

Arms 2 and 3 pass; arm 1 does not. The interval between 2 and 3 includes zero (-0.019 to +0.020), so by the rule the one with fewer passages wins: **arm 2**. The same holds with the copy threshold at 25%.

Hypothesis 1 (the header helps) was not confirmed, 2 (cutting by article) was, 3 (finer units on top) was not.

With the reranker (30 candidates for arms 2 and 3, against the current system: arm 0 with 20), questions without leak:

| System | Article recall in budget | Document recall@5 | Document MRR |
|---|---|---|---|
| Current (arm 0, reranked) | 0.314 | 0.564 | 0.652 |
| Arm 2, reranked | 0.356 (+0.017 to +0.069) | 0.596 (+0.004 to +0.058) | 0.685 |
| Arm 3, reranked | 0.350 (+0.007 to +0.067) | 0.607 (+0.015 to +0.071) | 0.687 |

Arms 2 and 3 do not differ from each other, so arm 2 stays by the same rule. The comparison changes two things at once: the cut and the candidates (20 to 30, needed to fill the budget).

For the answers, the model reads the passages that fit in 2,478 tokens, not the first 5: five one-article passages are less than half the text of five fixed windows.

## Answers on development

Both read what fits in 2,478 tokens. Questions without leak. Brackets are the 95% interval of the change.

| | No search | Arm 0, reranked | Arm 2, reranked | Arm 2 against arm 0 |
|---|---|---|---|---|
| Article citation F1 | 0.253 | 0.376 | 0.394 | -0.005 to +0.042 |
| Law citation F1 | 0.364 | 0.487 | 0.500 | -0.011 to +0.037 |
| Reference values in the answer | 0.336 | 0.318 | 0.322 | -0.041 to +0.048 |

The better search of arm 2 did not turn into clearly better answers. Both cite far better than no search.
