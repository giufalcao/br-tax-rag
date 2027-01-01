# 07. The test run of version 2

Written before running it. One run, both systems, nothing changes afterwards.

- **Systems:** arm 0 (fixed passages, 20 candidates) and arm 2 (one article per passage, 30 candidates), both hybrid with reranking, both reading what fits in 2,478 tokens.
- **Main number:** article citation F1 on the questions without leak, arm 2 against arm 0, paired bootstrap, 95% interval (`compare --without-leak`).
- **Also reported:** law citation F1, article recall@5, reference values in the answer, and the same over all questions.
- **Reading it:** arm 2 answers better only if the interval of the main number is above zero. Otherwise the report says it did not, whatever the search scores say.

Test labels without leak and unreviewed: 206 of 214. The development answers showed no clear difference (-0.005 to +0.042). The test question numbers are those of version 1, whose test results were already seen.

## Result

Pending.
