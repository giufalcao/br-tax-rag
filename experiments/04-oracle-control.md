# 04. Control: give the model the cited articles

Written before the code. This is a control, not a change to the system.

## Question

When an answer is wrong, is it because search did not bring the right articles, or because the model fails even with them?

## Control

Same model and same instructions as the system. The five passages are the ones that carry the cited articles, chosen to cover as many of them as possible, and completed with the passages search returned. A question whose cited articles are in no passage keeps the searched context, so it scores the same in both runs. The count is reported.

## Changed before the first run

An independent review found that the first version often gave the model the passage where a cited article only begins: in 337 of 1,137 pairs it held less than half of what the fullest passage holds. It now picks the passages that hold most of each article. The run with the old version was stopped before it called the model.

## How to read it

Development split, article citation F1, question by question, control minus system:

- **0.15 or more:** search is still the main limit. Work on indexing.
- **0.05 or less:** better search would change little. Look at the model and the reference answers.
- **In between:** both matter.

## Result

**Search is still the main limit.** Development split, 501 questions.

| Metric | System | With the cited articles | Change, 95% interval |
|---|---|---|---|
| Article citation F1 | 0.371 | 0.579 | +0.177 to +0.240 |
| Law citation F1 | 0.507 | 0.626 | +0.093 to +0.145 |
| Gold values in the answer | 0.344 | 0.371 | -0.010 to +0.065 |

The change in article F1 is 0.21, above the 0.15 line set before the run.

Two things it also shows. With the cited articles in front of it, the model still reaches only 0.58, so the model and the reference answers limit the result too. The share of gold values barely moves, so better search is not what fixes the values.

The control reads 1,106 of 1,297 cited article pairs. 13 questions have no passage for any of their cited articles. It cost US$ 0.20.
