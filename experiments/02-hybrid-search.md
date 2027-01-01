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

Pending.
