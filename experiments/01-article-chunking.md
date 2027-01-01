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

Pending.
