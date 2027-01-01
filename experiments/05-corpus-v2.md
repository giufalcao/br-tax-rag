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

Development questions, current system (hybrid search and reranker), 389 with article references: document recall@5 0.54 and article recall@5 0.31, against 0.64 and 0.41 on v1.1. Before accepting it, a reading error was ruled out. [scripts/corpus_gap.py](../scripts/corpus_gap.py) reproduces the checks below into [05-corpus-gap.json](05-corpus-gap.json). Their document recall counts the first 5 passages, not 5 laws, on 386 questions with article references in both versions:

- **Not the ruler.** The v1.1 predictions score the same with the v1.1 or the v2.0 references (0.58), and so do the v2.0 predictions (0.46).
- **Not the reading.** On the 250 documents whose text is about the same in both versions, and the 231 questions whose references are all among them, hybrid search without reranker gives document recall@5 0.658 on both, article recall@5 0.466 and 0.465.
- **The corpus changed.** 127 documents under 1,000 words in v1.1 are more than three times longer in v2.0, 96 of them cited by development questions. Examples: some rulings in v1.1 were a different act with the same number, and the revoked 1999 regulation (Decreto 3.000) was a 92-word stub and is now 147,000 words, never cited, competing with the current one.

Dropping passages helps only part of the way (hybrid, no reranker, article recall@5): 0.279 as it is, 0.295 without the revoked regulation, 0.305 without the former stubs that no development question cites. The rest comes from cited documents that are now long.
