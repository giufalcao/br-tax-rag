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

Reranker on arms 2 and 3: 30 candidates (at most 19 passages fit the budget). Pending.
