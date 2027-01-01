# 05. The same system on BR-TaxQA-R v2.0

Written before measuring.

## Problem

The v1.1 corpus has laws cut short: the Civil Code is only its header and the Constitution stops at art. 24. No change to search can recover text that is not there.

## Change

Only the dataset: [BR-TaxQA-R v2.0](https://github.com/eduseiti/br-taxqa-r_v2.0) by eduseiti, commit 9087e298, CC BY 4.0. Same chunking, embedder, hybrid search and reranker. Same development and test question numbers.

One difference in the ruler: article labels now come from the XML structure, not from finding "Art." in the text.

## Reading it

The reference answers and references of v2.0 differ from v1.1, so these numbers are not a before and after of the system. No decision rule: this is the new starting point.

A closed-book run on the v2.0 development questions is also made, to see what the generator already knows.

## Result

Pending.
