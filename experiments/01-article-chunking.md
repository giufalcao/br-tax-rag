# 01. Cut chunks at article boundaries

Written before the code.

## Problem

The baseline finds the right article in the first 5 passages 37% of the time (article recall@5, development split). Fixed-size passages start and end in the middle of articles.

## Change

One thing only: where the passages are cut.

- Consecutive whole articles share a passage while it fits in 2,000 characters.
- An article longer than that is cut as before, with the same 200 overlap.
- Same embedder, same size limit, same number of passages shown to the model.

## Hypothesis

Article recall@5 goes from 0.37 to at least 0.45.

## Decision rule

Keep it if, question by question on the development split:

- the 95% bootstrap interval of the change in article recall@5 is above zero, and
- document recall@5 drops by no more than 0.02.

Otherwise undo it and record why.

## Watch

Labels per passage. Article scores rise with wider labels, whether or not search got better.

## Result

**Rejected.** Article recall@5 did not move. Fixed-size passages stay the default.

Development split, search only. The interval is a paired bootstrap of the change.

| Metric | Fixed | By article | Change, 95% interval |
|---|---|---|---|
| Article recall@5 | 0.371 | 0.368 | -0.030 to +0.024 |
| Article recall@20 | 0.544 | 0.542 | -0.030 to +0.028 |
| Document recall@5 | 0.589 | 0.593 | -0.017 to +0.024 |
| Document recall@20 | 0.776 | 0.796 | +0.005 to +0.037 |
| Article precision@5 | 0.199 | 0.171 | -0.043 to -0.012 |

| Passages | Fixed | By article |
|---|---|---|
| Count | 8022 | 9575 |
| Mean characters | 1948 | 1538 |
| Mean article labels, retrieved | 2.49 | 1.52 |

## What I take from it

- Where the cut falls was not what kept the right article out of the top 5.
- The passages got shorter and carry fewer labels, so the same 5 show the model less text. That can hide a small gain. I did not test it.
- The gain in document recall@20 is small, and I looked at many metrics to find it. I don't count it.

The code stays behind `index --chunking article`, so the run can be repeated.
