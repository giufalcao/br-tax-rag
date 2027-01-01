# 07. The test run of version 2

Written before running it. One run, both systems, nothing changes afterwards.

- **Systems:** arm 0 (fixed passages, 20 candidates) and arm 2 (one article per passage, 30 candidates), both hybrid with reranking, both reading what fits in 2,478 tokens.
- **Main number:** article citation F1 on the questions without leak, arm 2 against arm 0, paired bootstrap, 95% interval (`compare --without-leak`).
- **Also reported:** law citation F1, article recall@5, reference values in the answer, and the same over all questions.
- **Reading it:** arm 2 answers better only if the interval of the main number is above zero. Otherwise the report says it did not, whatever the search scores say.

Test labels without leak and unreviewed: 206 of 214. The development answers showed no clear difference (-0.005 to +0.042). The test question numbers are those of version 1, whose test results were already seen.

## Result

Run on 2027-01-01 from commit 5227a35. Questions without leak.

| | Arm 0, fixed passages | Arm 2, one article | Change, 95% interval |
|---|---|---|---|
| **Article citation F1** | 0.384 | 0.421 | **-0.004 to +0.081** |
| Law citation F1 | 0.528 | 0.551 | -0.020 to +0.067 |
| Article recall@5 | 0.366 | 0.376 | -0.033 to +0.053 |
| Article recall within the context | 0.356 | 0.394 | -0.004 to +0.081 |
| Reference values in the answer | 0.310 | 0.327 | -0.045 to +0.078 |

Over all questions the article F1 change is -0.002 to +0.082.

**By the rule, arm 2 does not answer better.** The interval of the main number includes zero. The point estimate went up, but the test cannot tell it from chance, and the search gain seen in development is not confirmed here either.
