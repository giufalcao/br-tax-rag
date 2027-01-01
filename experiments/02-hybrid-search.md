# 02. Add keyword search to the embeddings

Written before the code.

## Problem

Tax questions use exact terms: the name of a deduction, a code, an amount, a law number. Embeddings match meaning and can rank a passage with the exact term below one that only sounds close. Article recall@5 is 0.37.

## Change

One thing only: how passages are ranked.

- BM25 over the same passages, k1 = 1.5, b = 0.75.
- Words are lowercased, accents removed, numbers kept. No stemming and no stop word list.
- The two rankings are merged by reciprocal rank fusion, k = 60.

These are common default values. I fix them now and do not tune them on the results.

## Hypothesis

Article recall@5 goes from 0.37 to at least 0.42.

## Decision rule

Keep it if, question by question on the development split:

- the 95% bootstrap interval of the change in article recall@5 is above zero, and
- document recall@5 drops by no more than 0.02.

Otherwise undo it and record why.

## Result

**Rejected by the rule.** Article recall@5 went from 0.371 to 0.380, and the interval includes zero. Embeddings alone stay the default.

Development split, search only. The interval is a paired bootstrap of the change.

| Metric | Embeddings | Hybrid | Change, 95% interval |
|---|---|---|---|
| Article recall@5 | 0.371 | 0.380 | -0.019 to +0.037 |
| Article recall@20 | 0.544 | 0.590 | +0.020 to +0.072 |
| Document recall@5 | 0.589 | 0.617 | +0.005 to +0.052 |
| Document recall@20 | 0.776 | 0.805 | +0.011 to +0.049 |
| Document MRR | 0.646 | 0.679 | +0.006 to +0.061 |

## What I take from it

- Keywords bring more of the right articles into the first 20, and do little for the first 5.
- Document scores did improve. I named article recall@5 before the run, so that is what decides. Moving the goal after seeing the numbers would make the rule worthless.
- A reranker reorders candidates, so a better set of 20 is what it needs. The next experiment can test it on the hybrid candidates, as its own hypothesis.

The code stays behind `retrieve --search hybrid`.
